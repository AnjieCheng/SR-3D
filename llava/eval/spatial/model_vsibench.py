import argparse
import copy
import itertools
import json
import math
import os
import re
from collections import defaultdict

import cv2
import numpy as np
import PIL
import torch
from datasets import load_dataset
from termcolor import colored
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.media import Box3D, Depth, Image, Mask, PointMap, PointMapNorm
from llava.mm_utils import (
    check_and_resize_pointmaps,
    dynamic_process_images_and_prompt,
    dynamic_process_xyzs,
    process_images,
    process_xyzs,
)
from llava.utils import disable_torch_init
from llava.utils import distributed as dist
from llava.utils.media import extract_media
from llava.utils.tokenizer import tokenize_conversation
from llava.utils.video_utils import VideoProcessor


def unproject(intrinsics, poses, depths, depth_scale):
    """
    intrinsics: (V, 4, 4)
    poses: (V, 4, 4)
    depths: (V, H, W)
    """
    V, H, W = depths.shape
    y = torch.arange(0, H).to(depths.device)
    x = torch.arange(0, W).to(depths.device)
    y, x = torch.meshgrid(y, x)

    x = x.unsqueeze(0).repeat(V, 1, 1).view(V, H * W)  # (V, H*W)
    y = y.unsqueeze(0).repeat(V, 1, 1).view(V, H * W)  # (V, H*W)

    fx = intrinsics[:, 0, 0].unsqueeze(-1).repeat(1, H * W)
    fy = intrinsics[:, 1, 1].unsqueeze(-1).repeat(1, H * W)
    cx = intrinsics[:, 0, 2].unsqueeze(-1).repeat(1, H * W)
    cy = intrinsics[:, 1, 2].unsqueeze(-1).repeat(1, H * W)

    z = depths.view(V, H * W) / depth_scale  # (V, H*W)
    x = (x - cx) * z / fx
    y = (y - cy) * z / fy
    cam_coords = torch.stack([x, y, z, torch.ones_like(x)], -1)  # (V, H*W, 4)

    world_coords = (poses @ cam_coords.permute(0, 2, 1)).permute(0, 2, 1)  # (V, H*W, 4)
    world_coords = world_coords[..., :3] / world_coords[..., 3].unsqueeze(-1)  # (V, H*W, 3)
    world_coords = world_coords.view(V, H, W, 3)

    return world_coords


def _remove_media_tokens(text: str) -> str:
    for token in ["<image>", "<video>"]:
        text = text.replace(token + "\n", "").replace("\n" + token, "").replace(token, "")
    return text.strip()


class ScannetppProcessor:
    def __init__(
        self,
        video_folder,
        num_frames=32,
    ):
        self.video_folder = os.path.join(video_folder, "data", "scannetpp", "raw")
        # check if the video folder exists
        if not os.path.exists(self.video_folder):
            raise FileNotFoundError(f"Video folder {self.video_folder} does not exist")
        self.num_frames = num_frames

    def process(self, scene_name):
        scene_folder = os.path.join(self.video_folder, scene_name)
        annotation_path = os.path.join(scene_folder, "iphone", "pose_intrinsic_imu.json")

        with open(annotation_path, "r") as f:
            annotation = json.load(f)

        sorted_annotation = dict(sorted(annotation.items()))
        frame_ids = list(sorted_annotation.keys())

        total_frames = len(frame_ids)
        sampled_indices = np.linspace(0, total_frames - 1, self.num_frames, dtype=int)
        sampled_frames = [frame_ids[i] for i in sampled_indices]

        depths = []
        poses = []
        rgb_frame_files = []

        for frame_id in sampled_frames:
            meta_info = sorted_annotation[frame_id]

            rgbs_path = os.path.join(scene_folder, "iphone", "rgb", f"{frame_id}.jpg")
            pil_image = PIL.Image.open(rgbs_path)
            rgb_h, rgb_w = pil_image.size
            rgb_frame_files.append(os.path.join(scene_folder, "iphone", "rgb", f"{frame_id}.jpg"))

            depth_path = os.path.join(scene_folder, "iphone", "depth", f"{frame_id}.png")
            depth_image = PIL.Image.open(depth_path)
            depth = np.array(depth_image).astype(np.int32)
            depth = cv2.resize(depth, (rgb_w, rgb_h), interpolation=cv2.INTER_NEAREST)

            depths.append(torch.from_numpy(depth))
            poses.append(torch.from_numpy(np.array(meta_info["aligned_pose"])))

        depths = torch.stack(depths)  # (V, H, W)
        poses = torch.stack([pose for pose in poses])

        depth_intrinsic = torch.from_numpy(np.array(meta_info["intrinsic"]))
        depth_intrinsic = depth_intrinsic.unsqueeze(0).repeat(len(sampled_frames), 1, 1)

        depth_scale = 1000
        world_coords = unproject(depth_intrinsic.float(), poses.float(), depths.float(), depth_scale)  # (V, H, W, 3)

        V, H, W, _ = world_coords.shape
        world_coords_list = [world_coords[v].numpy() for v in range(V)]

        # Rotate to our coordinate system
        R_xup = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]])
        rotated_coords = []
        for coords in world_coords_list:
            new_coords = coords.copy()
            rotated_coords.append(new_coords @ R_xup)
        flattened_rotated_coords = np.vstack([pm.reshape(-1, 3) for pm in rotated_coords])

        # Find min and max values across all points
        min_vals = flattened_rotated_coords.min(axis=0)
        max_vals = flattened_rotated_coords.max(axis=0)

        rotated_coords_norm = []
        for coords in rotated_coords:
            new_coords = coords.copy()
            new_coords = 2 * (new_coords - min_vals) / (max_vals - min_vals) - 1
            rotated_coords_norm.append(new_coords)

        return {
            "frame_files": rgb_frame_files,
            "world_coords": world_coords_list,
            "video_size": len(rgb_frame_files),
            "world_coords_norm": rotated_coords_norm,
        }


# Custom dataset class
class VSIBenchDataset(Dataset):
    def __init__(self, args, data_args, image_processor, tokenizer, world_size, global_rank):
        self.data_args = data_args
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.args = args

        # Load annotations
        questions = load_dataset("nyu-visionx/VSI-Bench")["test"].to_list()
        self.instances = questions[global_rank::world_size]

        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False

        self._video_processor = None  # lazy per worker
        self._scannetpp_processor = None  # lazy per worker

    def __getitem__(self, index):
        if self._video_processor is None:
            self._video_processor = VideoProcessor(
                video_folder=self.args.video_folder,
                frame_sampling_strategy="uniform",
            )
        if self._scannetpp_processor is None:
            self._scannetpp_processor = ScannetppProcessor(self.args.video_folder)
        instance = self.instances[index]

        if instance["dataset"] in ["arkitscenes", "scannet"]:
            if instance["dataset"] == "arkitscenes":
                video_id = f'{instance["dataset"]}/Validation/{instance["scene_name"]}'
            elif instance["dataset"] == "scannet":
                video_id = f'{instance["dataset"]}/{instance["scene_name"]}'

            video_dict = self._video_processor.process_3d_video(
                video_id,
                force_sample=True,
                frames_upbound=self.data_args.num_video_frames,
            )
        else:
            video_dict = self._scannetpp_processor.process(instance["scene_name"])

        if instance["question_type"] in [
            "object_counting",
            "room_size_estimation",
            "object_size_estimation",
            "object_abs_distance",
        ]:
            question = instance["question"] + " Answer with only a number without any other text."
            answer = instance["ground_truth"]
        elif instance["question_type"] == "object_rel_direction_hard":
            question = instance["question"].split("?")[0] + "?"
            answer = instance["ground_truth"]
        else:
            question = instance["question"]
            answer = instance["ground_truth"]

        if instance["options"] is not None:
            options = [f"({opt[0]}){opt[2:]}" for opt in instance["options"]]
            question = f"{question} Select from the following choices.\n" + "\n".join(options)
            answer = f"({instance['ground_truth']})"

        messages = [{"from": "human", "value": question}]

        # Extract media from the instance
        raw_medias = []
        for image_path in video_dict["frame_files"]:
            raw_medias.append(Image(image_path))

        for world_coord_norm in video_dict["world_coords_norm"]:
            raw_medias.append(PointMapNorm(world_coord_norm))

        # Remove media tokens from messages
        for message in messages:
            message["value"] = _remove_media_tokens(message["value"])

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

        if "pointmap_norm" in media:
            media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])

            if self.enable_dynamic_res_s2:
                raise NotImplementedError
            elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                processed_xyzs = dynamic_process_xyzs(media["pointmap_norm"], self.data_args)
            else:
                processed_xyzs = process_xyzs(media["pointmap_norm"], self.image_processor, self.data_args)

            block_lengths = [np.sum(block_lengths)]

        media["image"] = [_image.bfloat16() for _image in processed_images]

        media_config["image"]["block_lengths"] = block_lengths
        media_config["image"]["add_pe"] = [True] * processed_images.size(0)
        media.pop("pointmap", None)
        media.pop("mask", None)

        media["xyz"] = [_xyzs.bfloat16() for _xyzs in processed_xyzs]
        media.pop("pointmap_norm", None)

        input_ids = tokenize_conversation(messages, self.tokenizer, add_generation_prompt=True).unsqueeze(0)

        for key in instance:
            if instance[key] is None:
                instance[key] = []

        instance["question"] = question
        instance["answer"] = answer

        return input_ids, media, media_config, instance

    def __len__(self):
        return len(self.instances)


def _build_vsibench_dataloader(args, data_args, image_processor, tokenizer, world_size, global_rank):
    """Build DataLoader; dataset returns (input_ids, media, media_config, instance)."""
    dataset = VSIBenchDataset(args, data_args, image_processor, tokenizer, world_size, global_rank)
    num_workers = getattr(args, "num_workers", 4)
    loader = DataLoader(
        dataset,
        batch_size=1,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=lambda batch: batch[0],  # single sample, no batch dim
    )
    return loader, len(dataset)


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
    generation_config.do_sample = False

    # Prepare dataloader (dataset does full preprocessing in __getitem__)
    data_loader, dataset_len = _build_vsibench_dataloader(
        args, model.config, image_processor, model.tokenizer, world_size, global_rank
    )

    answer_all = []
    for input_ids, media, media_config, instance in tqdm(data_loader, total=dataset_len, disable=global_rank != 0):

        # Single sample (collate_fn=batch[0]); move media to cuda
        if "image" in media:
            media["image"] = [_image.cuda() for _image in media["image"]]
        if "xyz" in media:
            media["xyz"] = [_xyz.cuda() for _xyz in media["xyz"]]
        media["mask"] = [None for _ in media.get("image", [])]

        output_ids = model.generate(
            input_ids=input_ids.cuda(),
            media=media,
            media_config=media_config,
            generation_config=generation_config,
            logits_processor=None,
        )

        response = model.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()

        if instance.get("options") is None or len(instance["options"]) == 0:
            options = []
        else:
            options = instance["options"]

        print(colored(instance["question"], "red", attrs=["bold"]))
        if len(options) > 0:
            print(colored(options, "yellow", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(instance["answer"], "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

        answer_all.append(
            {
                "dataset": instance["dataset"],
                "sample_id": instance["id"].item() if hasattr(instance["id"], "item") else instance["id"],
                "pred_response": response,
                "options": options,
                "gt_response": instance["ground_truth"],
                "model_id": args.model_path,
                "question": instance["question"],
                "answer": instance["answer"],
                "question_type": instance["question_type"],
                "scene": instance["scene_name"],
            }
        )

    # Gather and save/evaluate like model_scanqa
    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)

    if dist.is_main():
        if dist.size() > 1:
            answer_all = list(itertools.chain(*answer_all))

        output_dir = os.path.expanduser(args.output_dir)
        os.makedirs(output_dir, exist_ok=True)

        # Save raw predictions
        with open(os.path.join(output_dir, "vsibench_output.json"), "w") as f:
            json.dump(answer_all, f, indent=2)

        # Also keep jsonl for compatibility if requested
        if args.answers_file:
            answers_file = os.path.expanduser(args.answers_file)
        else:
            answers_file = os.path.join(output_dir, "predictions.jsonl")
        os.makedirs(os.path.dirname(answers_file), exist_ok=True)
        with open(answers_file, "w") as f:
            for item in answer_all:
                f.write(json.dumps(item) + "\n")

        # Compute metrics using eval_vsibench logic
        from llava.eval.spatial.eval_vsibench import compute_vsibench_metrics

        metrics = compute_vsibench_metrics(answer_all)
        with open(os.path.join(output_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--video-folder", type=str, default="")
    parser.add_argument("--answers-file", type=str, default="")  # optional jsonl output
    parser.add_argument("--output-dir", type=str, default="")
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    eval_model(args)
