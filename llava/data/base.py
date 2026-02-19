import random
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

from llava.constants import PE_TOKEN
from llava.mm_utils import (
    check_and_resize_pointmaps,
    dynamic_process_images_and_prompt,
    dynamic_process_masks,
    dynamic_process_xyzs,
    dynamic_s2_process_images_and_prompt,
    dynamic_s2_process_masks,
    dynamic_s2_process_xyzs,
    process_depth,
    process_gt_depth,
    process_images,
    process_masks,
    process_xyzs,
    save_images_and_masks,
)
from llava.train.args import DataArguments
from llava.utils.logging import logger
from llava.utils.media import extract_media
from llava.utils.tokenizer import preprocess_conversation

__all__ = ["BaseDataset"]


def _process_mask(masks: List[Any], image_hw: tuple, data_args: DataArguments) -> torch.Tensor:
    return process_masks(masks, image_hw, data_args.image_processor, data_args)


def _process_xyz(xyzs: List[Any], data_args: DataArguments) -> torch.Tensor:
    return process_xyzs(xyzs, data_args.image_processor, data_args)


def _process_image(images: List[Any], data_args: DataArguments) -> torch.Tensor:
    return process_images(images, data_args.image_processor, data_args)


def _process_video(videos: List[Any], data_args: DataArguments) -> torch.Tensor:
    return [_process_image(video, data_args) for video in videos]


class BaseDataset(Dataset):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        data_args: DataArguments,
        global_batch_size: int,
        no_system_prompt: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.data_args = data_args
        self.no_system_prompt = no_system_prompt
        self.instances = []
        self.enable_dynamic_res = False
        self.enable_dynamic_res_s2 = False
        self.global_batch_size = global_batch_size
        self.is_svila = False
        self.is_token_sep = False
        self.append_pe = False

    def process(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def __getitem__(self, index: int) -> Dict[str, Any]:
        instance = self.instances[index]

        try:
            # Process instance to conversation
            conversation = self.process(instance)
            # Extract media from conversation
            media = extract_media(conversation, self.data_args)

            # Process media
            if "image" in media:
                if self.enable_dynamic_res_s2:
                    processed_images, block_sizes = dynamic_s2_process_images_and_prompt(
                        media["image"], conversation[0]["value"], self.data_args
                    )  # processed_images = (14, 3, 448, 448) --> 1+2x2+3x3=14
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_images, processed_prompt, block_lengths = dynamic_process_images_and_prompt(
                        media["image"], conversation[0]["value"], self.data_args
                    )  # processed_images = (1,3,448,448)
                    conversation[0]["value"] = processed_prompt
                else:
                    processed_images = _process_image(media["image"], self.data_args)
                    block_lengths = [1] * processed_images.size(0)
                # print("image: ", len(processed_images), processed_images[0].shape)

            if ("pointmap" in media) and ("box3d" in media) and (len(media["box3d"]) > 0) and self.is_svila:
                # pointmap+box3d --> video3dllm box convention
                # pointmap is in orginal world coordinate, for bbox extraction purpose
                # scannet have diff res for rgb/depth
                media["pointmap"] = check_and_resize_pointmaps(media["pointmap"], media["image"])

                if self.enable_dynamic_res_s2:
                    raise NotImplementedError
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs_world = dynamic_process_xyzs(media["pointmap"], self.data_args)
                else:
                    processed_xyzs_world = _process_xyz(media["pointmap"], self.data_args)

                processed_masks = []
                for per_frame_xyzs in processed_xyzs_world:
                    per_frame_masks = []
                    for box in media["box3d"]:
                        min_xyz = torch.tensor(box[:3]) - (torch.tensor(box[3:]) / 2)
                        max_xyz = torch.tensor(box[:3]) + (torch.tensor(box[3:]) / 2)
                        cur_object_patch = torch.all(
                            (min_xyz <= per_frame_xyzs) & (per_frame_xyzs <= max_xyz), dim=-1
                        )  # [H, W]

                        # Randomly decide whether to convert to a bounding box mask (50% chance)
                        if self.data_args.mask_to_box and cur_object_patch.any() and random.random() < 0.5:
                            indices = torch.nonzero(cur_object_patch, as_tuple=False)
                            min_idx = indices.min(dim=0).values
                            max_idx = indices.max(dim=0).values

                            bbox_mask = torch.zeros_like(cur_object_patch)
                            bbox_mask[min_idx[0] : max_idx[0] + 1, min_idx[1] : max_idx[1] + 1] = 1

                            per_frame_masks.append(bbox_mask)
                        else:
                            per_frame_masks.append(cur_object_patch)
                        # per_frame_masks.append(cur_object_patch)

                    processed_masks_per_image = torch.stack(per_frame_masks, dim=0)
                    processed_masks.append(processed_masks_per_image)

                # Post-processing: for each object, randomly select one non-zero mask per frame and zero out the rest
                if self.data_args.drop_multiview_mask and random.random() < 0.5:
                    num_frames = len(processed_masks)
                    num_objects = len(media["box3d"])
                    for obj_idx in range(num_objects):
                        mask_areas = [(t, processed_masks[t][obj_idx].sum().item()) for t in range(num_frames)]
                        nonzero_frames = sorted(
                            [t for t, area in mask_areas if area > 0], key=lambda x: -mask_areas[x][1]
                        )
                        # nonzero_frames = [t for t in range(num_frames) if processed_masks[t][obj_idx].any()]
                        if len(nonzero_frames) > 0:
                            # Select from the top three frames (or fewer if less than 3 available)
                            # selected_frame = random.choice(nonzero_frames)
                            top_frames = nonzero_frames[: min(3, len(nonzero_frames))]
                            selected_frame = random.choice(top_frames)
                            for t in range(num_frames):
                                if t != selected_frame:
                                    processed_masks[t][obj_idx] = torch.zeros_like(processed_masks[t][obj_idx])

            if ("obox3dmask" in media) and (len(media["obox3dmask"]) > 0) and self.is_svila:
                # obox3dmask --> embodiedscan oriented bbox convention
                processed_masks = media["obox3dmask"]
                num_frames = len(media["obox3dmask"])
                num_objects = len(media["obox3dmask"][0])
                for obj_idx in range(num_objects):
                    mask_areas = [(t, processed_masks[t][obj_idx].sum().item()) for t in range(num_frames)]
                    nonzero_frames = sorted([t for t, area in mask_areas if area > 0], key=lambda x: -mask_areas[x][1])
                    # nonzero_frames = [t for t in range(num_frames) if processed_masks[t][obj_idx].any()]
                    if len(nonzero_frames) > 0:
                        # Select from the top three frames (or fewer if less than 3 available)
                        # selected_frame = random.choice(nonzero_frames)
                        top_frames = nonzero_frames[: min(3, len(nonzero_frames))]
                        selected_frame = random.choice(top_frames)
                        for t in range(num_frames):
                            if t != selected_frame:
                                processed_masks[t][obj_idx] = torch.zeros_like(processed_masks[t][obj_idx])

                        if self.data_args.mask_to_box and random.random() < 0.5:
                            # Convert the selected frame mask into a box mask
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
                target_size = (
                    self.data_args.image_processor.size["height"],
                    self.data_args.image_processor.size["width"],
                )
                processed_masks = [
                    F.interpolate(mask.unsqueeze(1), size=target_size, mode="nearest").squeeze(1)
                    for mask in processed_masks
                ]

            if ("pointmap_norm" in media) and self.is_svila:
                # pointmap_norm is for 3d pe, normed and re-aligned to match single image depth range/axis
                # scannet have diff res for rgb/depth
                media["pointmap_norm"] = check_and_resize_pointmaps(media["pointmap_norm"], media["image"])

                if self.enable_dynamic_res_s2:
                    raise NotImplementedError
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs = dynamic_process_xyzs(media["pointmap_norm"], self.data_args)
                else:
                    processed_xyzs = _process_xyz(media["pointmap_norm"], self.data_args)

                # Overwrite block_lengths
                block_lengths = [np.sum(block_lengths)]

                # print("xyz: ", len(processed_xyzs), processed_xyzs[0].shape)

            if ("depth" in media) and self.is_svila:
                xyzs = [process_depth(depth) for depth in media["depth"]]
                if self.enable_dynamic_res_s2:
                    processed_xyzs, xyz_block_sizes = dynamic_s2_process_xyzs(
                        xyzs, self.data_args
                    )  # processed_xyzs = (14, 3, 448, 448) --> 1+2x2+3x3=14
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs = dynamic_process_xyzs(xyzs, self.data_args)  # processed_xyzs = (x,448,448,3)
                else:
                    processed_xyzs = _process_xyz(xyzs, self.data_args)

            if ("gt_depth" in media) and self.is_svila:
                xyzs = [process_gt_depth(gt_depth) for gt_depth in media["gt_depth"]]
                if self.enable_dynamic_res_s2:
                    processed_xyzs, xyz_block_sizes = dynamic_s2_process_xyzs(
                        xyzs, self.data_args
                    )  # processed_xyzs = (14, 3, 448, 448) --> 1+2x2+3x3=14
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    processed_xyzs = dynamic_process_xyzs(xyzs, self.data_args)  # processed_xyzs = (1,3,448,448)
                else:
                    processed_xyzs = _process_xyz(xyzs, self.data_args)

            if ("mask" in media) and self.is_svila:
                # NOTE: hot fix for multi-view dataset, should store image_hw for all region dataset json next time
                if "image_hw" in instance:
                    image_hw = instance["image_hw"]
                elif "image_size" in instance["frames"][0]:
                    # image_size is wh
                    image_wh = instance["frames"][0]["image_size"]
                    image_hw = [image_wh[1], image_wh[0]]
                else:
                    raise KeyError("image_hw not found")

                # NOTE(anjie): should support s2 region extraction later, now just follow regiongpt
                if self.enable_dynamic_res_s2:
                    # TODO: should loop through each image-mask pairs to support multiview
                    processed_masks, mask_block_sizes = dynamic_s2_process_masks(
                        media["mask"], image_hw, self.data_args
                    )
                elif self.enable_dynamic_res and self.data_args.image_aspect_ratio == "dynamic":
                    # TODO: should loop through each image-mask pairs to support multiview
                    processed_masks = dynamic_process_masks(media["mask"], image_hw, self.data_args)
                else:
                    processed_masks = _process_mask(media["mask"], image_hw, self.data_args)

            if ("video" in media) and self.is_svila:
                if self.enable_dynamic_res_s2 or self.enable_dynamic_res:
                    raise NotImplementedError
                conversation[0]["value"] = conversation[0]["value"].replace("<vila/video>", "")
                processed_images = _process_image(media["video"][0], self.data_args)
                block_lengths = [1] * processed_images.size(0)

            # print(conversation[0]["value"])
            # Prepare "input_ids" and "labels" for training
            data = preprocess_conversation(conversation, self.tokenizer, no_system_prompt=self.no_system_prompt)

            if "image" in media or "video" in media:
                num_images = processed_images.size(0)
            else:
                num_images = 0
                block_lengths = [0]

            if "image" in media or "video" in media:
                data["image"] = processed_images
            if "image" in media and self.enable_dynamic_res_s2:
                data["block_sizes"] = block_sizes
            if "image" in media or "video" in media:
                data["block_lengths"] = [block_lengths]
            if ("depth" in media or "gt_depth" in media or "pointmap_norm" in media) and self.is_svila:
                data["xyz"] = processed_xyzs

            if "mask" in media:
                data["mask"] = processed_masks
                data["num_masks"] = [len(media["mask"])]
                if len(data["mask"]) != num_images:
                    print(num_images, len(data["mask"]))
                    raise ValueError(f"Region data but got 0-length mask input.")
            else:
                data["mask"] = [None] * num_images  # handle multi image inputs
                data["num_masks"] = [0] * num_images

            # Overwrite mask
            if ("pointmap" in media) and ("box3d" in media) and (len(media["box3d"]) > 0) and self.is_svila:
                data["mask"] = processed_masks
                data["num_masks"] = [len(media["box3d"])]

            if ("obox3dmask" in media) and (len(media["obox3dmask"]) > 0) and self.is_svila:
                data["mask"] = processed_masks
                data["num_masks"] = [len(media["obox3dmask"][0])]

            if self.is_token_sep:
                if self.append_pe:
                    data["add_pe"] = [1] * num_images
                else:
                    data["add_pe"] = [0] * num_images

                    if "xyz" not in data:
                        # print("no pe data, use zeros like placeholder for xyz")
                        data["xyz"] = torch.zeros_like(processed_images).permute(0, 2, 3, 1)
            else:
                data["add_pe"] = [1] * num_images

            if self.is_svila and "image" in media:
                assert processed_images.size(0) == processed_xyzs.size(
                    0
                ), f"image/depth size mismatch: image {processed_images.size(0)}, {processed_xyzs.size(0)}"

            assert int(np.sum(block_lengths)) == num_images, f"{np.sum(block_lengths)}, {num_images}"

        except Exception as e:
            logger.exception(f"Error processing instance '{instance}': '{e}'. Resampling.")
            return self.__getitem__(random.randint(0, len(self.instances) - 1))

        return data

    def __len__(self) -> int:
        return len(self.instances)
