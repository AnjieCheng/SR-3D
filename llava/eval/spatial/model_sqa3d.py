import argparse
import itertools
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from termcolor import colored
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.media import Image, PointMapNorm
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


def clean_answer(data):
    data = data.lower()
    data = re.sub("[ ]+$", "", data)
    data = re.sub("^[ ]+", "", data)
    data = re.sub(" {2,}", " ", data)

    data = re.sub(r"\.[ ]{2,}", ". ", data)
    data = re.sub("[^a-zA-Z0-9,'\\s\\-:]+", "", data)
    data = re.sub("ç", "c", data)
    data = re.sub("’", "'", data)
    data = re.sub(r"\bletf\b", "left", data)
    data = re.sub(r"\blet\b", "left", data)
    data = re.sub(r"\btehre\b", "there", data)
    data = re.sub(r"\brigth\b", "right", data)
    data = re.sub(r"\brght\b", "right", data)
    data = re.sub(r"\bbehine\b", "behind", data)
    data = re.sub(r"\btv\b", "TV", data)
    data = re.sub(r"\bchai\b", "chair", data)
    data = re.sub(r"\bwasing\b", "washing", data)
    data = re.sub(r"\bwaslked\b", "walked", data)
    data = re.sub(r"\boclock\b", "o'clock", data)
    data = re.sub(r"\bo\'[ ]+clock\b", "o'clock", data)

    # digit to word, only for answer
    data = re.sub(r"\b0\b", "zero", data)
    data = re.sub(r"\bnone\b", "zero", data)
    data = re.sub(r"\b1\b", "one", data)
    data = re.sub(r"\b2\b", "two", data)
    data = re.sub(r"\b3\b", "three", data)
    data = re.sub(r"\b4\b", "four", data)
    data = re.sub(r"\b5\b", "five", data)
    data = re.sub(r"\b6\b", "six", data)
    data = re.sub(r"\b7\b", "seven", data)
    data = re.sub(r"\b8\b", "eight", data)
    data = re.sub(r"\b9\b", "nine", data)
    data = re.sub(r"\b10\b", "ten", data)
    data = re.sub(r"\b11\b", "eleven", data)
    data = re.sub(r"\b12\b", "twelve", data)
    data = re.sub(r"\b13\b", "thirteen", data)
    data = re.sub(r"\b14\b", "fourteen", data)
    data = re.sub(r"\b15\b", "fifteen", data)
    data = re.sub(r"\b16\b", "sixteen", data)
    data = re.sub(r"\b17\b", "seventeen", data)
    data = re.sub(r"\b18\b", "eighteen", data)
    data = re.sub(r"\b19\b", "nineteen", data)
    data = re.sub(r"\b20\b", "twenty", data)
    data = re.sub(r"\b23\b", "twenty-three", data)

    # misc
    # no1, mat2, etc
    data = re.sub(r"\b([a-zA-Z]+)([0-9])\b", r"\g<1>", data)
    data = re.sub(r"\ba\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\ban\b ([a-zA-Z]+)", r"\g<1>", data)
    data = re.sub(r"\bthe\b ([a-zA-Z]+)", r"\g<1>", data)

    data = re.sub(r"\bbackwards\b", "backward", data)

    return data


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


class SQA3DDataset(Dataset):
    """SQA3D dataset that does full preprocessing in __getitem__.

    Returns per item: (input_ids, media, media_config, instance)
    so the main loop only needs model.generate(...).
    """

    def __init__(self, data_path, data_args, image_processor, tokenizer, args, world_size: int, global_rank: int):
        self.data_path = data_path
        self.data_args = data_args
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.args = args

        questions = json.load(open(os.path.expanduser(data_path)))
        self.instances = questions[global_rank::world_size]

        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False
        self._video_processor = VideoProcessor(
            video_folder=self.args.video_folder,
            frame_sampling_strategy="uniform",
        )

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, idx):
        instance = self.instances[idx]
        question = _remove_media_tokens(instance["conversations"][0]["value"])

        video_dict = self._video_processor.process_3d_video(
            instance["video"],
            force_sample=True,
            frames_upbound=32,
        )

        # Build messages with raw media objects
        raw_medias = []
        for image_path in video_dict["frame_files"]:
            raw_medias.append(Image(image_path))
        for world_coord_norm in video_dict["world_coords_norm"]:
            raw_medias.append(PointMapNorm(world_coord_norm))

        messages = [{"from": "human", "value": question}]
        for m in messages:
            m["value"] = _remove_media_tokens(m["value"])
        messages[0]["value"] = raw_medias + [messages[0]["value"]]

        media = extract_media(messages, self.data_args)
        media_config = defaultdict(dict)

        # Process media
        processed_images = process_images(media["image"], self.image_processor, self.data_args)
        media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])
        processed_xyzs = process_xyzs(media["pointmap_norm"], self.image_processor, self.data_args)
        block_lengths = [1] * processed_images.size(0)

        media["xyz"] = [_xyz.bfloat16() for _xyz in processed_xyzs]
        media["image"] = [_img.bfloat16() for _img in processed_images]
        media_config["image"]["add_pe"] = [True] * processed_images.size(0)
        media_config["image"]["block_lengths"] = [int(sum(block_lengths))]
        media.pop("pointmap_norm", None)

        input_ids = tokenize_conversation(messages, self.tokenizer, add_generation_prompt=True).unsqueeze(0)
        return input_ids, media, media_config, instance


def _build_sqa3d_dataloader(args, data_args, image_processor, tokenizer, world_size, global_rank):
    """Build DataLoader; dataset returns (input_ids, media, media_config, instance)."""
    dataset = SQA3DDataset(
        data_path=args.question_file,
        data_args=data_args,
        image_processor=image_processor,
        tokenizer=tokenizer,
        args=args,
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

    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    dataloader, dataset_len = _build_sqa3d_dataloader(
        args, model.config, image_processor, model.tokenizer, world_size, global_rank
    )

    answer_all = []
    for input_ids, media, media_config, instance in tqdm(dataloader, total=dataset_len, disable=global_rank != 0):

        media["image"] = [_img.cuda() for _img in media["image"]]
        media["xyz"] = [_xyz.cuda() for _xyz in media["xyz"]]
        media["mask"] = [None for _ in media["image"]]

        output_ids = model.generate(
            input_ids=input_ids.cuda(),
            media=media,
            media_config=media_config,
            generation_config=generation_config,
            logits_processor=None,
        )
        response = model.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        question = _remove_media_tokens(instance["conversations"][0]["value"])

        print(colored(question, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(instance["conversations"][1]["value"], "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        answer_all.append(
            {
                "dataset": instance["metadata"]["dataset"],
                "sample_id": instance["id"],
                "pred_response": response,
                "gt_response": instance["conversations"][1]["value"],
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
        with open(f"{output_dir}/sqa3d_output.json", "w") as f:
            json.dump(answer_all, f)
        print(f"Saved sqa3d_output.json to {output_dir}")

        correct_per_type = defaultdict(list)

        for item in answer_all:
            pred = clean_answer(item["pred_response"])
            gt = clean_answer(item["gt_response"])
            correct_per_type[item["question_type"]].append(int(pred == gt))
            correct_per_type["all"].append(int(pred == gt))

        metrics = {}
        for k in correct_per_type:
            metrics[k] = np.mean(correct_per_type[k]) * 100

        # Define the scores
        count = len(answer_all)
        metrics["count"] = count

        # Print the scores
        print(f"count: {count}")
        for k in metrics:
            print(f"{k}: {metrics[k]:.2f}")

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
