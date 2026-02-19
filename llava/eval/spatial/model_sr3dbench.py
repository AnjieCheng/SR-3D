import argparse
import itertools
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from termcolor import colored
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.data.dataset_impl.video3d import project_3d_box_to_2d_batch
from llava.media import Image, OBox3DMask, PointMapNorm
from llava.mm_utils import (
    check_and_resize_pointmaps,
    dynamic_process_images_and_prompt,
    dynamic_process_xyzs,
    process_images,
    process_xyzs,
)
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from llava.utils.video_utils import VideoProcessor


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


# Custom dataset class
class CustomDataset(Dataset):
    def __init__(self, args, data_args, image_processor, tokenizer, world_size, global_rank):
        self.data_args = data_args
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.args = args

        # Load annotations
        questions = json.load(open(os.path.expanduser(args.question_file)))
        self.instances = questions[global_rank::world_size]

        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False

        self.video_processor = VideoProcessor(
            video_folder=args.video_folder,
            frame_sampling_strategy="uniform",
        )

    def __getitem__(self, index):
        instance = self.instances[index]
        messages = [{"from": "human", "value": instance["conversations"][0]["value"]}]

        video_dict = self.video_processor.process_3d_video(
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

        obb_corners = instance["obb_corners"]
        image_size = instance["image_hw"]
        processed_masks = project_3d_box_to_2d_batch(
            obb_corners, video_dict["image_intrinsic"], video_dict["poses"], image_size
        )
        processed_masks = [torch.tensor(_mask) for _mask in processed_masks]
        for _mask in processed_masks:
            raw_medias.append(OBox3DMask(_mask))

        messages[0]["value"] = raw_medias + [messages[0]["value"]]

        media = extract_media(messages, self.data_args)
        media_config = defaultdict(dict)

        # Process media
        if "image" in media:
            if self.enable_dynamic_res_s2:
                raise NotImplementedError
            elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
                    media["image"], messages[0]["value"], self.data_args
                )  # processed_images = (1,3,448,448)
                messages[0]["value"] = processed_prompt
            else:
                processed_images = process_images(media["image"], self.image_processor, self.data_args)
                block_lengths = [1] * processed_images.size(0)

        if ("obox3dmask" in media) and (len(media["obox3dmask"]) > 0):
            processed_masks = media["obox3dmask"]
            num_frames = len(media["obox3dmask"])
            num_objects = len(media["obox3dmask"][0])
            for obj_idx in range(num_objects):
                mask_areas = [(t, processed_masks[t][obj_idx].sum().item()) for t in range(num_frames)]
                nonzero_frames = sorted([t for t, area in mask_areas if area > 0], key=lambda x: -mask_areas[x][1])
                if len(nonzero_frames) > 0:
                    # Select from the top three frames (or fewer if less than 3 available)
                    top_frames = nonzero_frames[: min(3, len(nonzero_frames))]
                    selected_frame = top_frames[0]
                    for t in range(num_frames):
                        if t != selected_frame:
                            processed_masks[t][obj_idx] = torch.zeros_like(processed_masks[t][obj_idx])

                    # convert into box mask
                    mask = processed_masks[selected_frame][obj_idx]
                    y_indices, x_indices = torch.where(mask > 0)
                    if len(y_indices) > 0 and len(x_indices) > 0:
                        ymin, ymax = y_indices.min().item(), y_indices.max().item()
                        xmin, xmax = x_indices.min().item(), x_indices.max().item()
                        box_mask = torch.zeros_like(mask)
                        box_mask[ymin : ymax + 1, xmin : xmax + 1] = 1  # Fill the bounding box
                        processed_masks[selected_frame][obj_idx] = box_mask

            if self.enable_dynamic_res_s2 or self.enable_dynamic_res:
                raise NotImplementedError
            target_size = (self.data_args.image_processor.size["height"], self.data_args.image_processor.size["width"])
            processed_masks = [
                F.interpolate(mask.unsqueeze(1), size=target_size, mode="nearest").squeeze(1)
                for mask in processed_masks
            ]

        if "pointmap_norm" in media:
            media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])

            if self.enable_dynamic_res_s2:
                raise NotImplementedError
            elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                processed_xyzs = dynamic_process_xyzs(media["pointmap_norm"], self.data_args)
            else:
                processed_xyzs = process_xyzs(media["pointmap_norm"], self.image_processor, self.data_args)

            # Overwrite block_lengths
            block_lengths = [np.sum(block_lengths)]

        media["image"] = [_image.bfloat16() for _image in processed_images]
        media_config["image"]["add_pe"] = [True] * processed_images.size(0)

        media["mask"] = [_masks.bfloat16() for _masks in processed_masks]
        media_config["image"]["block_lengths"] = block_lengths
        media.pop("pointmap", None)

        media["xyz"] = [_xyzs.bfloat16() for _xyzs in processed_xyzs]
        media.pop("pointmap_norm", None)
        media.pop("obox3dmask", None)
        input_ids = tokenize_conversation(messages, self.tokenizer, add_generation_prompt=True).unsqueeze(0)

        return input_ids, media, media_config, instance

    def __len__(self):
        return len(self.instances)


def _build_sr3dbench_dataloader(args, data_args, image_processor, tokenizer, world_size, global_rank):
    """Build DataLoader; dataset returns (input_ids, media, media_config, instance)."""
    dataset = CustomDataset(
        args=args,
        data_args=data_args,
        image_processor=image_processor,
        tokenizer=tokenizer,
        world_size=world_size,
        global_rank=global_rank,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=getattr(args, "num_workers", 4),
        collate_fn=lambda batch: batch[0],  # return single sample
    )
    return dataloader, len(dataset)


def eval_model(args):
    # Model
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()
    model.to(dtype=torch.bfloat16)
    model.config.model_dtype = "torch.bfloat16"
    image_processor = model.vision_tower.image_processor

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Prepare data list
    dataloader, dataset_len = _build_sr3dbench_dataloader(
        args, model.config, image_processor, model.tokenizer, world_size, global_rank
    )

    answer_all = []
    for input_ids, media, media_config, instance in tqdm(dataloader, total=dataset_len, disable=global_rank != 0):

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
            print(colored(instance["conversations"][0]["value"], "red", attrs=["bold"]))
            print(colored(response, "green", attrs=["bold"]))
            print(colored(instance["conversations"][1]["value"], "blue", attrs=["bold"]))
            print(colored("-" * 100, "yellow", attrs=["bold"]))
        else:
            response = ""

        # Keep full instance plus prediction for rich evaluation
        item = dict(instance)
        item["question"] = instance["conversations"][0]["value"]
        item["gt_response"] = instance["conversations"][1]["value"]
        item["pred_response"] = response
        item["question_type"] = instance["question_type"]
        answer_all.append(item)

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)

    if dist.is_main():
        if dist.size() > 1:
            answer_all = list(itertools.chain(*answer_all))

        output_dir = os.path.expanduser(args.output_dir)
        os.makedirs(output_dir, exist_ok=True)

        # Save raw predictions
        with open(os.path.join(output_dir, "sr3dbench_output.json"), "w") as f:
            json.dump(answer_all, f, indent=2)
        print(f"Saved sr3dbench_output.json to {output_dir}")

        # Also save jsonl for debugging
        jsonl_path = os.path.join(output_dir, "predictions.jsonl")
        with open(jsonl_path, "w") as f:
            for item in answer_all:
                f.write(json.dumps(item) + "\n")

        # Compute metrics using eval_sr3dbench logic
        from llava.eval.spatial.eval_sr3dbench import compute_sr3dbench_metrics

        metrics = compute_sr3dbench_metrics(answer_all)
        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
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
