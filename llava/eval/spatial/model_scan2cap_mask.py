import argparse
import itertools
import json
import os
from collections import defaultdict

import cv2
import numpy as np
import torch
from termcolor import colored
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.media import Image, PointMapNorm
from llava.mm_utils import check_and_resize_pointmaps, process_images, process_xyzs
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from llava.utils.video_utils import VideoProcessor


def _scan2cap_question_modifier(text: str) -> str:
    text = text.replace("<coord>", "<mask>")
    return text.strip()


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


class Scan2CapMaskDataset(Dataset):
    def __init__(self, data_path, data_args, image_processor, tokenizer, world_size, global_rank, args):
        self.data_path = data_path
        self.data_args = data_args
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.args = args

        # Load annotations
        questions = json.load(open(os.path.expanduser(data_path)))
        self.instances = questions[global_rank::world_size]

        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False

        self._video_processor = VideoProcessor(
            video_folder=self.args.video_folder,
            frame_sampling_strategy="uniform",
        )

    def __getitem__(self, index):
        instance = self.instances[index]
        sam_file_path = os.path.join(
            self.args.video_folder, "svila_processed", "scan2cap_masks", f"{instance['id']}.npy"
        )

        if os.path.exists(sam_file_path):
            assert not self.enable_dynamic_res and not self.enable_dynamic_res_s2
            sam_masks = np.load(sam_file_path).astype(np.uint8)

            messages = [{"from": "human", "value": instance["conversations"][0]["value"]}]

            video_dict = self._video_processor.process_3d_video(
                instance["video"],
                force_sample=True,
                frames_upbound=32,
            )

            # Extract media from the instance
            raw_medias = []
            for image_path in video_dict["frame_files"]:
                raw_medias.append(Image(image_path))

            for world_coord_norm in video_dict["world_coords_norm"]:
                raw_medias.append(PointMapNorm(world_coord_norm))

            # Remove media tokens from messages
            for message in messages:
                message["value"] = _remove_media_tokens(message["value"])

            messages[0]["value"] = _scan2cap_question_modifier(messages[0]["value"])
            messages[0]["value"] = raw_medias + [messages[0]["value"]]

            media = extract_media(messages, self.data_args)
            media_config = defaultdict(dict)

            # Process media
            processed_images = process_images(media["image"], self.image_processor, self.data_args)
            block_lengths = [1] * processed_images.size(0)

            # Use sam instead
            crop_size = self.image_processor.size
            processed_masks = [
                torch.tensor(
                    cv2.resize(m, (crop_size["width"], crop_size["height"]), interpolation=cv2.INTER_NEAREST)[None]
                )
                for m in sam_masks
            ]

            # Overwrite block_lengths
            block_lengths = [np.sum(block_lengths)]

            media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])
            processed_xyzs = process_xyzs(media["pointmap_norm"], self.image_processor, self.data_args)

            media["image"] = [_image.bfloat16() for _image in processed_images]

            media["mask"] = [_masks.bfloat16() for _masks in processed_masks]
            media_config["image"]["add_pe"] = [True] * processed_images.size(0)
            media_config["image"]["block_lengths"] = block_lengths

            media["xyz"] = [_xyzs.bfloat16() for _xyzs in processed_xyzs]
            media.pop("pointmap_norm", None)

            input_ids = tokenize_conversation(messages, self.tokenizer, add_generation_prompt=True).unsqueeze(0)

            instance.pop("box_input", None)
            instance["question"] = messages[0]["value"].replace("<image>", "")

            return input_ids, media, media_config, instance

        else:
            instance.pop("box_input", None)
            return [], [], [], instance

    def __len__(self):
        return len(self.instances)


def _build_scan2cap_dataloader(args, data_args, image_processor, tokenizer, world_size, global_rank):
    """Build DataLoader for Scan2Cap; heavy video/media work runs in dataset __getitem__ (workers)."""
    dataset = Scan2CapMaskDataset(
        args.question_file, data_args, image_processor, tokenizer, world_size, global_rank, args
    )
    num_workers = getattr(args, "num_workers", 4)
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=lambda batch: batch[0],  # return single sample, no batch dim
    )
    return loader, len(dataset)


def eval_model(args):
    # Model
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SR-3D model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    image_processor = model.vision_tower.image_processor
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = "torch.bfloat16"

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Prepare dataloader (video + media processing inside Dataset __getitem__)
    data_loader, dataset_len = _build_scan2cap_dataloader(
        args, model.config, image_processor, model.tokenizer, world_size, global_rank
    )

    answer_all = []
    for input_ids, media, media_config, instance in tqdm(data_loader, total=dataset_len):

        if len(input_ids) > 0:

            # Single sample (collate_fn=batch[0]); move to cuda
            media["image"] = [_image.cuda() for _image in media["image"]]
            media["xyz"] = [_xyz.cuda() for _xyz in media["xyz"]]
            media["mask"] = [_mask.cuda() for _mask in media["mask"]]

            output_ids = model.generate(
                input_ids=input_ids.cuda(),
                media=media,
                media_config=media_config,
                generation_config=generation_config,
                logits_processor=None,
            )

            response = model.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

            print(colored(instance["question"], "red", attrs=["bold"]))
            print(colored(response, "green", attrs=["bold"]))
            print(colored(instance["annotations"][0], "blue", attrs=["bold"]))
            print(colored("-" * 100, "yellow", attrs=["bold"]))

        else:
            response = ""

        answer_all.append(
            {
                "dataset": instance["metadata"]["dataset"],
                "sample_id": instance["id"],
                "pred_response": response,
                "gt_response": instance["annotations"],
                "model_id": args.model_path,
                "question_type": instance["metadata"]["question_type"],
                "scene": instance["video"],
            }
        )

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)

    if dist.is_main():
        # If distributed, all_gather returns list[list[dict]]; flatten it.
        if dist.size() > 1:
            answer_all = list(itertools.chain(*answer_all))

        output_dir = os.path.expanduser(args.output_dir)
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/scan2cap_mask_output.json", "w") as f:
            json.dump(answer_all, f)
        print(f"Saved scan2cap_mask_output.json to {output_dir}")

        from llava.eval.caption_eval.bleu.bleu import Bleu
        from llava.eval.caption_eval.cider.cider import Cider
        from llava.eval.caption_eval.meteor.meteor import Meteor
        from llava.eval.caption_eval.rouge.rouge import Rouge

        cider = Cider()
        bleu = Bleu()
        meteor = Meteor()
        rouge = Rouge()

        res, gts = {}, {}
        for item in answer_all:
            res[item["sample_id"]] = [
                "sos " + item["pred_response"].replace(".", " . ").replace(",", " , ").lower() + " eos"
            ]
            gts[item["sample_id"]] = [
                "sos " + it.replace(".", " . ").replace(",", " , ").lower() + " eos" for it in item["gt_response"]
            ]

        cider_score = cider.compute_score(gts, res)
        bleu_score = bleu.compute_score(gts, res)
        meteor_score = meteor.compute_score(gts, res)
        rouge_score = rouge.compute_score(gts, res)

        # Define the scores
        count = len(gts)
        cider = cider_score[0] * 100
        bleu = bleu_score[0][-1] * 100
        meteor = meteor_score[0] * 100
        rouge = rouge_score[0] * 100

        # Print the scores
        print(f"count: {count}")
        print(f"CIDER: {cider}")
        print(f"BLEU: {bleu}")
        print(f"METEOR: {meteor}")
        print(f"Rouge: {rouge}")

        metrics = {"count": count, "cider": cider, "bleu": bleu, "meteor": meteor, "rouge": rouge}

        with open(f"{args.output_dir}/metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--question-file", type=str, default="")
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    eval_model(args)
