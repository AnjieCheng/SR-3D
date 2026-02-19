# Copyright 2024 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# SPDX-License-Identifier: Apache-2.0

# dynamic_preprocess and find_closest_aspect_ratio are referenced from https://github.com/OpenGVLab/InternVL

import base64
import copy
import os
import tempfile
from io import BytesIO

import cv2
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from pycocotools import mask as cocomask
from transformers import StoppingCriteria

from llava.constants import DEFAULT_IMAGE_TOKEN


def check_and_resize_pointmaps(pointmaps, images):
    """
    Resize a list of numpy pointmaps to match the size of a corresponding list of PIL images.
    Uses nearest neighbor interpolation.
    """
    if len(pointmaps) != len(images):
        raise ValueError(
            f"The lengths of pointmaps and images lists must be equal. Got {len(pointmaps)} and {len(images)}"
        )

    resized_pointmaps = []
    for pointmap, image in zip(pointmaps, images):
        target_size = image.size  # (W, H) in PIL format
        target_size = (target_size[0], target_size[1])  # Ensure (width, height) format for cv2
        resized_pointmap = cv2.resize(pointmap, target_size, interpolation=cv2.INTER_NEAREST)
        resized_pointmaps.append(resized_pointmap)

    return resized_pointmaps


def depth_to_points(depth, intrinsic=None, R=None, t=None):
    if depth.dim() == 2:
        depth = depth.unsqueeze(0)  # Add a "batch" dimension if needed
    if depth.dim() != 3:
        raise ValueError(f"Expected depth to have 2 or 3 dims, got {depth.dim()}")

    device = depth.device
    dtype = depth.dtype

    # Default transforms if not provided
    if R is None:
        R = torch.eye(3, device=device, dtype=dtype)
    if t is None:
        t = torch.zeros(3, device=device, dtype=dtype)

    _, H, W = depth.shape  # depth has shape (1, H, W)
    y, x = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype), torch.arange(W, device=device, dtype=dtype), indexing="ij"
    )
    # Map from [0..W-1] and [0..H-1] to [-1..1]
    u_norm = 2.0 * (x / (W - 1)) - 1.0  # shape (H, W)
    v_norm = 2.0 * (y / (H - 1)) - 1.0  # shape (H, W)

    z_vals = -1.0 + 2.0 * depth  # shape (1, H, W)
    u_norm = u_norm.unsqueeze(0)  # (1, H, W)
    v_norm = v_norm.unsqueeze(0)  # (1, H, W)

    X = u_norm * z_vals  # (1, H, W)
    Y = v_norm * z_vals  # (1, H, W)
    Z = z_vals  # (1, H, W)

    points = torch.cat([X, Y, Z], dim=0).reshape(3, -1).T  # (H*W, 3)
    points = (R @ points.T).T + t.unsqueeze(0)  # (H*W, 3)

    return points


def depth_to_points_np(depth, intrinsic=None, R=None, t=None):
    if depth.ndim == 2:
        depth = depth[np.newaxis, ...]
    if depth.ndim != 3:
        raise ValueError(f"Expected depth to have 2 or 3 dims, got {depth.ndim}")

    # Default transforms if not provided
    if R is None:
        R = np.eye(3, dtype=depth.dtype)
    if t is None:
        t = np.zeros(3, dtype=depth.dtype)

    _, H, W = depth.shape  # depth has shape (1, H, W)
    # Create row and column indices
    y = np.arange(H, dtype=depth.dtype)
    x = np.arange(W, dtype=depth.dtype)
    # Use meshgrid with indexing='ij' to get shape (H, W)
    yy, xx = np.meshgrid(y, x, indexing="ij")

    # Normalize x, y to range [-1..1]
    u_norm = 2.0 * (xx / (W - 1)) - 1.0  # shape (H, W)
    v_norm = 2.0 * (yy / (H - 1)) - 1.0  # shape (H, W)

    z_vals = -1.0 + 2.0 * depth  # shape (1, H, W)

    u_norm_3d = u_norm[np.newaxis, ...]  # (1, H, W)
    v_norm_3d = v_norm[np.newaxis, ...]  # (1, H, W)

    X = u_norm_3d * z_vals  # (1, H, W)
    Y = v_norm_3d * z_vals  # (1, H, W)
    Z = z_vals  # (1, H, W)

    points = np.concatenate([X, Y, Z], axis=0)  # (3, H, W)
    points = points.transpose(1, 2, 0)  # (H, W, 3)

    points_2d = points.reshape(-1, 3)  # (H*W, 3)
    points_2d = points_2d @ R.T + t  # apply rotation & translation
    points = points_2d.reshape(H, W, 3)  # back to (H, W, 3)

    return points


def get_frame_from_vcap(vidcap, num_frames=10, max_fps=0.0, fps=None, frame_count=None, video_file_name=None):
    import cv2

    if fps == None or frame_count == None:
        # if one of fps or frame_count is None, still recompute
        fps = vidcap.get(cv2.CAP_PROP_FPS)
        frame_count = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0 or frame_count == 0:
        print(f"Video file not found. return empty images. {video_file_name}")
        return [
            Image.new("RGB", (720, 720)),
        ] * num_frames, 0

    duration = frame_count / fps
    frame_interval = frame_count // num_frames
    if frame_interval == 0 and frame_count <= 1:
        print(f"frame_interval is equal to 0. return empty image. {video_file_name}")
        return [
            Image.new("RGB", (720, 720)),
        ] * num_frames, 0
    # print("duration:", duration, "frames:", frame_count, "intervals:", frame_interval)

    images = []
    count = 0
    success = True
    frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)
    while success:
        # print("frame_count:", frame_count, "count:", count, "num_frames:", num_frames, "frame_interval:", frame_interval)
        if frame_count >= num_frames:
            success, frame = vidcap.read()
            if count in frame_indices:
                try:
                    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    im_pil = Image.fromarray(img)
                    images.append(im_pil)
                except BaseException:
                    continue
                if len(images) >= num_frames:
                    return images, num_frames
            count += 1
        else:
            # Left padding frames if the video is not long enough
            success, frame = vidcap.read()
            if success:
                try:
                    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    im_pil = Image.fromarray(img)
                    images.append(im_pil)
                except BaseException:
                    continue
                count += 1
            else:
                break
    if len(images) == 0:
        raise ValueError("Did not find enough frames in the video. return empty image.")

    return images, len(images)


def get_frame_from_vcap_with_fps(vidcap, num_frames=10, max_fps=0.0, fps=None, frame_count=None, video_file_name=None):
    """
    num_frames is the max number of frames the model can support.
    frame_count is the number of frames in the input video.
    max_fps is the max FPS of the model can support.
    fps is the fps of the input video.
    """

    import random

    import cv2

    if fps == None or frame_count == None:
        # if one of fps or frame_count is None, still recompute
        fps = vidcap.get(cv2.CAP_PROP_FPS)
        frame_count = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps == 0 or frame_count == 0:
        print(f"Video file not found. return empty images. {video_file_name}")
        empty_video_frames = int(random.uniform(2, 8 * max_fps))
        return [
            Image.new("RGB", (720, 720)),
        ] * empty_video_frames, 0

    duration = frame_count / fps
    # print("duration:", duration, "frames:", frame_count, "fps:", fps, "num_frames:", num_frames, "max_fps:", max_fps)
    # If the video is too long (longer than max_fps and num_frames can support),
    # we will use lower fps to sample frames.
    if duration >= num_frames / max_fps:
        frame_interval = frame_count // num_frames

        # If the video is too short, we will skip the video if there is only one frame.
        if frame_interval == 0 and frame_count <= 1:
            print(f"frame_interval is equal to 0. return empty image. {video_file_name}")
            empty_video_frames = int(random.uniform(2, 8 * max_fps))
            return [
                Image.new("RGB", (720, 720)),
            ] * empty_video_frames, 0

        images = []
        count = 0
        success = True
        frame_indices = np.linspace(0, frame_count - 1, num_frames, dtype=int)

        while success:
            if frame_count >= num_frames:
                # success, frame = vidcap.read()
                if count in frame_indices:
                    success, frame = vidcap.read()
                    try:
                        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        im_pil = Image.fromarray(img)
                        images.append(im_pil)
                    except:
                        # print("Failed to read frame:", count)
                        continue
                    if len(images) >= num_frames:
                        return images, num_frames
                else:
                    success = vidcap.grab()
                count += 1
            else:
                # Left padding frames if the video is not long enough
                success, frame = vidcap.read()
                if success:
                    try:
                        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        im_pil = Image.fromarray(img)
                        images.append(im_pil)
                    except:
                        # print("Failed to read frame:", count)
                        continue
                    count += 1
                else:
                    break
    else:
        frames_required = int(duration * max_fps)
        frame_indices = np.linspace(0, frame_count - 1, frames_required, dtype=int)
        if frames_required == 0:
            print(f"frames_required is fewer than 2. Duration {duration}, return empty image.")
            empty_video_frames = int(random.uniform(2, 8 * max_fps))
            return [
                Image.new("RGB", (720, 720)),
            ] * empty_video_frames, 0
        elif frames_required == 1:
            frame_indices = np.linspace(0, frame_count - 1, 2, dtype=int)
        images = []
        count = 0
        looked = 0
        success = True

        while success:
            success, frame = vidcap.read()
            if success and (looked in frame_indices):
                try:
                    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    im_pil = Image.fromarray(img)
                    images.append(im_pil)
                except:
                    continue
                count += 1
            looked += 1

    if len(images) == 0:
        empty_video_frames = int(random.uniform(2, 8 * max_fps))
        return [
            Image.new("RGB", (720, 720)),
        ] * empty_video_frames, 0
    else:
        return images, len(images)


def opencv_extract_frames(vpath_or_bytesio, frames=6, max_fps=0.0, fps=None, frame_count=None):
    """
    Extract frames from a video using OpenCV.

    Args:
        vpath_or_bytesio (str or BytesIO): Path to the video file or BytesIO object containing the video.
        frames (int): Number of frames to extract from the video.
        fps (float): Frames per second of the video. If 0.0, the function will extract frames at equal intervals.

    Returns:
        list: List of PIL Images extracted from the video.

    Raises:
        NotImplementedError: If the type of `vpath_or_bytesio` is not supported.
    """
    import cv2

    if isinstance(vpath_or_bytesio, str):
        vidcap = cv2.VideoCapture(vpath_or_bytesio)
        if max_fps > 0.0:
            return get_frame_from_vcap_with_fps(
                vidcap, frames, max_fps, fps=fps, frame_count=frame_count, video_file_name=vpath_or_bytesio
            )
        return get_frame_from_vcap(
            vidcap, frames, max_fps, fps=fps, frame_count=frame_count, video_file_name=vpath_or_bytesio
        )
    elif isinstance(vpath_or_bytesio, (BytesIO,)):
        # assuming mp4
        with tempfile.NamedTemporaryFile(delete=True, suffix=".mp4") as temp_video:
            temp_video.write(vpath_or_bytesio.read())
            temp_video_name = temp_video.name
            vidcap = cv2.VideoCapture(temp_video_name)
            if max_fps > 0.0:
                return get_frame_from_vcap_with_fps(
                    vidcap, frames, max_fps, fps=fps, frame_count=frame_count, video_file_name=temp_video_name
                )
            return get_frame_from_vcap(
                vidcap, frames, max_fps, fps=fps, frame_count=frame_count, video_file_name=temp_video_name
            )
    else:
        raise NotImplementedError(type(vpath_or_bytesio))


def load_image_from_base64(image):
    return Image.open(BytesIO(base64.b64decode(image)))


def expand2square(pil_img, background_color):
    """
    Expand the given PIL image to a square shape by adding padding.

    Parameters:
    - pil_img: The PIL image to be expanded.
    - background_color: The color of the padding to be added.

    Returns:
    - The expanded PIL image.

    If the image is already square, it is returned as is.
    If the image is wider than it is tall, padding is added to the top and bottom.
    If the image is taller than it is wide, padding is added to the left and right.
    """
    width, height = pil_img.size
    if pil_img.mode == "L":
        background_color = background_color[0]
    if width == height:
        return pil_img
    elif width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    else:
        result = Image.new(pil_img.mode, (height, height), background_color)
        result.paste(pil_img, ((height - width) // 2, 0))
        return result


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=384, use_thumbnail=True):

    ########################################################################
    # Helper Functions
    ########################################################################

    def get_dimensions(img):
        """Return (width, height) for either NumPy or PIL image."""
        if isinstance(img, np.ndarray):
            h, w = img.shape[:2]  # shape = (H, W, C)
            return w, h
        elif isinstance(img, Image.Image):
            return img.size  # (width, height)
        else:
            raise TypeError("Input image must be either a NumPy array or a PIL Image.")

    def resize_image(img, new_width, new_height):
        """Resize using cv2 for NumPy arrays, or .resize() for PIL."""
        if isinstance(img, np.ndarray):
            # cv2.resize expects (width, height) in (cols, rows) format
            # use nearest for binary mask
            if img.dtype == np.uint8:
                return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
            else:
                return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        elif isinstance(img, Image.Image):
            return img.resize((new_width, new_height))
        else:
            raise TypeError("Unsupported image type for resizing.")

    def crop_image(img, x1, y1, x2, y2):
        """Crop using slicing for NumPy, or .crop() for PIL."""
        if isinstance(img, np.ndarray):
            return img[y1:y2, x1:x2, ...]
        elif isinstance(img, Image.Image):
            return img.crop((x1, y1, x2, y2))
        else:
            raise TypeError("Unsupported image type for cropping.")

    orig_width, orig_height = get_dimensions(image)
    aspect_ratio = orig_width / orig_height

    # calculate the existing image aspect ratio
    target_ratios = {
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    }
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = resize_image(image, target_width, target_height)
    processed_images = []
    for i in range(blocks):
        x1, y1, x2, y2 = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = crop_image(resized_img, x1, y1, x2, y2)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = resize_image(image, image_size, image_size)
        processed_images.append(thumbnail_img)

    return processed_images


def dynamic_s2_preprocess(image, s2_scales=[384, 768, 1152], max_num=12, image_size=384):

    ########################################################################
    # Helper Functions
    ########################################################################

    def get_dimensions(img):
        """Return (width, height) for either NumPy or PIL image."""
        if isinstance(img, np.ndarray):
            h, w = img.shape[:2]  # shape = (H, W, C)
            return w, h
        elif isinstance(img, Image.Image):
            return img.size  # (width, height)
        else:
            raise TypeError("Input image must be either a NumPy array or a PIL Image.")

    def resize_image(img, new_width, new_height):
        """Resize using cv2 for NumPy arrays, or .resize() for PIL."""
        if isinstance(img, np.ndarray):
            # cv2.resize expects (width, height) in (cols, rows) format
            if img.dtype == np.uint8:
                return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_NEAREST)
            else:
                return cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
        elif isinstance(img, Image.Image):
            return img.resize((new_width, new_height))
        else:
            raise TypeError("Unsupported image type for resizing.")

    def crop_image(img, x1, y1, x2, y2):
        """Crop using slicing for NumPy, or .crop() for PIL."""
        if isinstance(img, np.ndarray):
            return img[y1:y2, x1:x2, ...]
        elif isinstance(img, Image.Image):
            return img.crop((x1, y1, x2, y2))
        else:
            raise TypeError("Unsupported image type for cropping.")

    orig_width, orig_height = get_dimensions(image)
    aspect_ratio = orig_width / orig_height
    min_num = (s2_scales[-1] // s2_scales[0]) ** 2  # at least use number of tiles as the largest scale

    processed_images = []

    ##########################################################################################
    ############# Add tiles for all but the last scale using fixed squre ratio ###############
    ##########################################################################################

    for scale in s2_scales[:-1]:
        target_width = image_size * (scale // s2_scales[0])
        target_height = image_size * (scale // s2_scales[0])
        blocks = (scale // s2_scales[0]) ** 2

        # resize the image
        resized_img = resize_image(image, target_width, target_height)
        for i in range(blocks):
            x1, y1, x2, y2 = (
                (i % (target_width // image_size)) * image_size,
                (i // (target_width // image_size)) * image_size,
                ((i % (target_width // image_size)) + 1) * image_size,
                ((i // (target_width // image_size)) + 1) * image_size,
            )
            # split the image
            split_img = crop_image(resized_img, x1, y1, x2, y2)
            processed_images.append(split_img)

    ##########################################################################################
    ################ Add tiles for the last scale using dynamic aspect ratio #################
    ##########################################################################################

    # calculate the existing image aspect ratio
    target_ratios = {
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    }
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(aspect_ratio, target_ratios, orig_width, orig_height, image_size)

    # calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # resize the image
    resized_img = resize_image(image, target_width, target_height)
    for i in range(blocks):
        x1, y1, x2, y2 = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        # split the image
        split_img = crop_image(resized_img, x1, y1, x2, y2)
        processed_images.append(split_img)

    return processed_images, (target_aspect_ratio[1], target_aspect_ratio[0])


def dynamic_process_images_and_prompt(images, prompt, data_args, image_folder=None, max_tiles=None):
    prompt = prompt.split(DEFAULT_IMAGE_TOKEN)
    idx = 0
    all_images = []
    block_lengths = []
    for img in images:
        processed_images = process_image(img, data_args, image_folder, enable_dynamic_res=True, max_tiles=max_tiles)
        block_lengths.append(len(processed_images))
        all_images.append(processed_images)
        prompt.insert(idx + 1, f"{DEFAULT_IMAGE_TOKEN}\n" * processed_images.shape[0])
        idx += 2
    prompt = "".join(prompt)
    if all_images:
        all_images = torch.cat(all_images)
    else:
        all_images = None
        prompt = prompt.replace(DEFAULT_IMAGE_TOKEN, "")
    return all_images, prompt, block_lengths


def dynamic_s2_process_images_and_prompt(images, prompt, data_args, image_folder=None):
    idx = 0
    all_images = []
    all_block_size = []
    for img in images:
        processed_images, block_size = process_image(img, data_args, image_folder, enable_dynamic_s2=True)
        all_images.append(processed_images)
        all_block_size.append(block_size)
        idx += 2
    if all_images:
        all_images = torch.cat(all_images)
    else:
        all_images = None
    return all_images, all_block_size


def process_image(
    image_file, data_args, image_folder, enable_dynamic_res=False, enable_dynamic_s2=False, max_tiles=None
):
    processor = data_args.image_processor
    if isinstance(image_file, str):
        if image_folder is not None:
            image = Image.open(os.path.join(image_folder, image_file)).convert("RGB")
        else:
            image = Image.open(image_file).convert("RGB")
    else:
        # image is stored in bytearray
        image = image_file
    image = image.convert("RGB")
    if hasattr(data_args.image_processor, "crop_size"):
        # CLIP vision tower
        crop_size = data_args.image_processor.crop_size
    else:
        # SIGLIP vision tower
        assert hasattr(data_args.image_processor, "size")
        crop_size = data_args.image_processor.size
    if "dynamic_s2" in data_args.image_aspect_ratio and enable_dynamic_s2:
        assert crop_size["height"] == crop_size["width"]
        images, block_size = dynamic_s2_preprocess(
            image, s2_scales=data_args.s2_scales, max_num=data_args.max_tiles, image_size=crop_size["height"]
        )
        images = [processor.preprocess(image, return_tensors="pt")["pixel_values"][0] for image in images]
        return torch.stack(images), block_size
    if "dynamic" in data_args.image_aspect_ratio and enable_dynamic_res:
        assert crop_size["height"] == crop_size["width"]
        if max_tiles is not None:
            max_num = max_tiles
        else:
            max_num = data_args.max_tiles
        images = dynamic_preprocess(image, min_num=data_args.min_tiles, max_num=max_num, image_size=crop_size["height"])
        images = [processor.preprocess(image, return_tensors="pt")["pixel_values"][0] for image in images]
        return torch.stack(images)

    if data_args.image_aspect_ratio == "resize":
        image = image.resize((crop_size["width"], crop_size["height"]))
    if data_args.image_aspect_ratio == "pad":

        def expand2square(pil_img, background_color):
            width, height = pil_img.size
            if width == height:
                return pil_img
            elif width > height:
                result = Image.new(pil_img.mode, (width, width), background_color)
                result.paste(pil_img, (0, (width - height) // 2))
                return result
            else:
                result = Image.new(pil_img.mode, (height, height), background_color)
                result.paste(pil_img, ((height - width) // 2, 0))
                return result

        image = expand2square(image, tuple(int(x * 255) for x in processor.image_mean))
        image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
    else:
        # Using default behavior of the vision encoder
        # For CLIP, default is central crop
        # For Radio, default is central crop
        # For Siglip, default is resize
        # For InternVIT, default is resize
        image = processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
    return image


def process_images(images, image_processor, model_cfg, enable_dynamic_res=False):
    model_cfg.image_processor = image_processor
    new_images = [process_image(image, model_cfg, None, enable_dynamic_res=enable_dynamic_res) for image in images]

    if all(x.shape == new_images[0].shape for x in new_images):
        if len(new_images[0].shape) == 4:
            new_images = torch.cat(new_images, dim=0)
        elif len(new_images[0].shape) == 3:
            new_images = torch.stack(new_images, dim=0)
        else:
            raise ValueError(f"new_images rank does not equal to 4, rank: {len(new_images[0].shape)}")
    else:
        raise ValueError("The shape of images in new_images is different!")
    return new_images


def dynamic_process_xyzs(xyzs, data_args, image_folder=None, max_tiles=None):
    all_xyzs = []
    for xyz in xyzs:
        processed_xyzs = process_xyz(xyz, data_args, enable_dynamic_res=True, max_tiles=max_tiles)
        all_xyzs.append(processed_xyzs)
    if all_xyzs:
        all_xyzs = torch.cat(all_xyzs)
    else:
        all_xyzs = None
    return all_xyzs


def dynamic_s2_process_xyzs(xyzs, data_args):
    all_xyzs = []
    all_block_size = []
    for xyz in xyzs:
        processed_xyzs, block_size = process_xyz(xyz, data_args, enable_dynamic_s2=True)
        all_xyzs.append(processed_xyzs)
        all_block_size.append(block_size)
    if all_xyzs:
        all_xyzs = torch.cat(all_xyzs)
    else:
        all_xyzs = None
    return all_xyzs, all_block_size


def process_depth(depth_file, depth_folder=None):
    # this is for processing single-view relative depth w/o camera into xyzs
    if isinstance(depth_file, str):
        if depth_folder is not None:
            depth = Image.open(os.path.join(depth_folder, depth_file))
        else:
            depth = Image.open(depth_file)
    else:
        depth = depth_file

    # Depth is stored in PIL, trun to np and range [0,1]
    depth = np.array(depth) / 255  # (h,w)

    # TODO: need to align axis to compat with multi-view setup
    depth = depth_to_points_np(depth)
    return depth


def process_gt_depth(gt_depth):

    if gt_depth.raw_depth is None and isinstance(gt_depth.path, str):
        gt_depth.raw_depth = Image.open(gt_depth.path)

    depth_image = gt_depth.raw_depth
    camera = gt_depth.camera
    assert depth_image.size == tuple(camera["depth_size"])
    depth_width, depth_height = camera["depth_size"]
    image_width, image_height = camera["image_size"]

    # 1. resize to image_size (w,h)
    resized_depth_image = gt_depth.raw_depth.resize(camera["image_size"], Image.NEAREST)

    # 2. rescale the depth image
    resized_depth_image = np.array(resized_depth_image)
    rescaled_depth_image = resized_depth_image / camera["depth_scale"]

    # 3. preprocess intrinsic based on rescale
    intrinsic = camera["intrinsic"]
    if len(intrinsic.shape) == 2:
        intrinsic = intrinsic[None, :, :]  # (1, 4, 4) or (B, 4, 4)

    intrinsic[:, 0] /= depth_width / image_width  # width
    intrinsic[:, 1] /= depth_height / image_height  # height

    if intrinsic.shape[0] == 1:
        intrinsic = intrinsic.squeeze(0)

    # 4. Create a mesh grid of normlized pixel coordinates
    height, width = rescaled_depth_image.shape
    x_indices, y_indices = np.meshgrid(np.arange(width), np.arange(height))
    x_indices_flat = x_indices.flatten()
    y_indices_flat = y_indices.flatten()
    depth_flat = rescaled_depth_image.flatten()

    x_normalized = (x_indices_flat - intrinsic[0, 2]) / intrinsic[0, 0]
    y_normalized = (y_indices_flat - intrinsic[1, 2]) / intrinsic[1, 1]

    # 5. Compute 3D points in camera space
    x_camera = x_normalized * depth_flat
    y_camera = y_normalized * depth_flat
    z_camera = depth_flat
    camera_points = np.vstack((x_camera, y_camera, z_camera)).T

    # 6. Append 1 to the points to make them homogeneous
    ones = np.ones((camera_points.shape[0], 1))
    homogeneous_camera_points = np.hstack((camera_points, ones))

    # 7. Apply the transformation (extrinsic matrix)
    world_points_homogeneous = homogeneous_camera_points @ camera["extrinsic"].T
    world_points = world_points_homogeneous[:, :3]
    world_points = world_points.reshape(height, width, 3)
    return world_points


def process_xyz(xyz, data_args, enable_dynamic_res=False, enable_dynamic_s2=False, max_tiles=None):
    if hasattr(data_args.image_processor, "crop_size"):
        # CLIP vision tower
        crop_size = data_args.image_processor.crop_size
    else:
        # SIGLIP vision tower
        assert hasattr(data_args.image_processor, "size")
        crop_size = data_args.image_processor.size
    if "dynamic_s2" in data_args.image_aspect_ratio and enable_dynamic_s2:
        assert crop_size["height"] == crop_size["width"]
        xyzs, block_size = dynamic_s2_preprocess(
            xyz, s2_scales=data_args.s2_scales, max_num=data_args.max_tiles, image_size=crop_size["height"]
        )
        xyzs = [torch.tensor(_xyz) for _xyz in xyzs]
        return torch.stack(xyzs), block_size
    if "dynamic" in data_args.image_aspect_ratio and enable_dynamic_res:
        assert crop_size["height"] == crop_size["width"]
        if max_tiles is not None:
            max_num = max_tiles
        else:
            max_num = data_args.max_tiles
        xyzs = dynamic_preprocess(xyz, min_num=data_args.min_tiles, max_num=max_num, image_size=crop_size["height"])
        xyzs = [torch.tensor(_xyz) for _xyz in xyzs]
        return torch.stack(xyzs)

    # if data_args.image_aspect_ratio == "resize":
    xyz = cv2.resize(xyz, (crop_size["width"], crop_size["height"]), interpolation=cv2.INTER_AREA)
    if data_args.image_aspect_ratio == "pad":
        raise NotImplementedError

    return torch.tensor(xyz)


def process_xyzs(xyzs, image_processor, model_cfg, enable_dynamic_res=False, intrinsics=None):
    model_cfg.image_processor = image_processor
    point_maps = [process_xyz(xyz, model_cfg, enable_dynamic_res=enable_dynamic_res) for xyz in xyzs]

    # print("point_maps[0]: ", point_maps[0].shape)
    if all(x.shape == point_maps[0].shape for x in point_maps):
        if len(point_maps[0].shape) == 4:
            point_maps = torch.cat(point_maps, dim=0)
        elif len(point_maps[0].shape) == 3:
            point_maps = torch.stack(point_maps, dim=0)
        else:
            raise ValueError(f"point_maps rank does not equal to 4, rank: {len(point_maps[0].shape)}")
    else:
        raise ValueError("The shape of points in point_maps is different!")
    return point_maps


def dynamic_process_masks(masks, image_hw, data_args, max_tiles=None):
    all_masks = []

    # Loop through masks in each image
    for masks_per_image in masks:
        # NOTE: each masks_per_image is a Mask media (can be 0 length list or multiple in content)
        content = masks_per_image.content
        modality = masks_per_image.modality_type

        if len(content) < 1:
            processed_masks = None
        else:
            processed_masks_per_image = []
            for per_mask in content:
                # this returns a mask in each tiles, concatenated (eg, [7, 448, 448])
                per_mask_in_tiles = process_mask(
                    per_mask, modality, image_hw, data_args, enable_dynamic_res=True, max_tiles=max_tiles
                )
                processed_masks_per_image.append(per_mask_in_tiles)

            # [num_masks, num_tiles, res, res] --> [num_tiles, num_masks, res, res]
            processed_masks = torch.stack(processed_masks_per_image, dim=0)
            processed_masks = rearrange(processed_masks, "n_m n_t ... -> n_t n_m ...")

            if processed_masks is not None:
                # Extend the flat list with each (num_masks, res, res) tensor
                all_masks.extend([processed_masks[tile_idx] for tile_idx in range(processed_masks.shape[0])])

    return all_masks


def dynamic_s2_process_masks(masks, image_hw, data_args):
    all_masks = []
    all_block_size = []
    for mask in masks:
        processed_masks, block_size = process_mask(mask, image_hw, data_args, enable_dynamic_s2=True)
        all_masks.append(processed_masks)
        all_block_size.append(block_size)
    if all_masks:
        all_masks = torch.cat(all_masks)
    else:
        all_masks = None
    return all_masks, all_block_size


def process_masks(masks, image_hw, image_processor, model_cfg, enable_dynamic_res=False):
    model_cfg.image_processor = image_processor

    masks_list = []
    for masks_per_image in masks:
        # NOTE: each masks_per_image is a Mask media (can be 0 length list or multiple in content)
        content = masks_per_image.content
        modality = masks_per_image.modality_type
        if len(content) < 1:
            processed_masks = None
        else:
            processed_masks_per_image = [
                process_mask(mask, modality, image_hw, model_cfg, enable_dynamic_res=enable_dynamic_res)
                for mask in masks_per_image.content
            ]
            processed_masks = torch.stack(processed_masks_per_image, dim=0)
        masks_list.append(processed_masks)
    # print("processed_masks: ", torch.stack(processed_masks, dim=0).shape)
    return masks_list


def process_mask(
    content, modality_type, image_hw, data_args, enable_dynamic_res=False, enable_dynamic_s2=False, max_tiles=None
):
    def clamp(bbox, image_h, image_w):
        x1, y1, x2, y2 = map(int, bbox)

        x1 = max(0, min(x1, image_w))
        x2 = max(0, min(x2, image_w))

        y1 = max(0, min(y1, image_h))
        y2 = max(0, min(y2, image_h))

        return x1, y1, x2, y2

    image_height, image_width = image_hw
    if modality_type == "rle":
        rle = content
        m = cocomask.decode(rle)
        m = m.astype(np.uint8)
    elif modality_type == "segmentation":
        polygen = content
        rle = cocomask.frPyObjects(polygen, image_height, image_width)
        m = cocomask.decode(rle)
        m = np.sum(m, axis=2)  # sometimes there are multiple binary map (corresponding to multiple segs)
        m = m.astype(np.uint8)  # convert to np.uint8

    elif modality_type == "mask":
        m = content

    else:
        bbox = content
        m = np.zeros((image_height, image_width), dtype=np.uint8)
        x1, y1, x2, y2 = clamp(bbox, image_height, image_width)
        m[y1:y2, x1:x2] = 1

    if hasattr(data_args.image_processor, "crop_size"):
        # CLIP vision tower
        crop_size = data_args.image_processor.crop_size
    else:
        # SIGLIP vision tower
        assert hasattr(data_args.image_processor, "size")
        crop_size = data_args.image_processor.size
    if "dynamic_s2" in data_args.image_aspect_ratio and enable_dynamic_s2:
        assert crop_size["height"] == crop_size["width"]
        masks, block_size = dynamic_s2_preprocess(
            m, s2_scales=data_args.s2_scales, max_num=data_args.max_tiles, image_size=crop_size["height"]
        )
        masks = [torch.tensor(_mask) for _mask in masks]
        return torch.stack(masks), block_size
    if "dynamic" in data_args.image_aspect_ratio and enable_dynamic_res:
        assert crop_size["height"] == crop_size["width"]
        if max_tiles is not None:
            max_num = max_tiles
        else:
            max_num = data_args.max_tiles
        masks = dynamic_preprocess(m, min_num=data_args.min_tiles, max_num=max_num, image_size=crop_size["height"])
        masks = [torch.tensor(_mask) for _mask in masks]
        return torch.stack(masks)

    mask = cv2.resize(m, (crop_size["width"], crop_size["height"]), interpolation=cv2.INTER_NEAREST)
    # if data_args.image_aspect_ratio == "resize":
    #     mask = cv2.resize(m, (crop_size["width"], crop_size["height"]), interpolation=cv2.INTER_NEAREST)
    # if data_args.image_aspect_ratio == "pad":
    #     raise NotImplementedError
    return torch.tensor(mask)


def tokenizer_image_token(prompt, tokenizer, return_tensors=None):
    return tokenizer(prompt, return_tensors=return_tensors).input_ids[0]


def is_gemma_tokenizer(tokenizer):
    return "gemma" in tokenizer.__class__.__name__.lower()


def get_model_name_from_path(model_path):
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith("checkpoint-"):
        return model_paths[-2] + "_" + model_paths[-1]
    else:
        return model_paths[-1]


class KeywordsStoppingCriteria(StoppingCriteria):
    def __init__(self, keywords, tokenizer, input_ids):
        self.keywords = keywords
        self.keyword_ids = []
        self.max_keyword_len = 0
        for keyword in keywords:
            cur_keyword_ids = tokenizer(keyword).input_ids
            if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
                cur_keyword_ids = cur_keyword_ids[1:]
            if len(cur_keyword_ids) > self.max_keyword_len:
                self.max_keyword_len = len(cur_keyword_ids)
            self.keyword_ids.append(torch.tensor(cur_keyword_ids))
        self.tokenizer = tokenizer
        self.start_len = input_ids.shape[1]

    def call_for_batch(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        offset = min(output_ids.shape[1] - self.start_len, self.max_keyword_len)
        self.keyword_ids = [keyword_id.to(output_ids.device) for keyword_id in self.keyword_ids]
        for keyword_id in self.keyword_ids:
            if (output_ids[0, -keyword_id.shape[0] :] == keyword_id).all():
                return True
        outputs = self.tokenizer.batch_decode(output_ids[:, -offset:], skip_special_tokens=True)[0]
        for keyword in self.keywords:
            if keyword in outputs:
                return True
        return False

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        outputs = []
        for i in range(output_ids.shape[0]):
            outputs.append(self.call_for_batch(output_ids[i].unsqueeze(0), scores))
        return all(outputs)


# TODO(anjie): a helper function for sanity check mask preprocessing
def save_images_and_masks(processed_images, processed_masks, output_dir="output_visuals"):
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Convert tensors to NumPy arrays for saving
    images = processed_images.permute(0, 2, 3, 1).cpu().numpy()  # (batch, height, width, channels)
    masks = processed_masks.cpu().numpy()  # (num_tiles * num_regions, height, width)

    num_tiles = processed_images.shape[0]
    num_regions = processed_masks.shape[0] // num_tiles

    # Normalize images to [0, 255] and convert to PIL format
    pil_images = [(images[i] * 255).astype(np.uint8) for i in range(images.shape[0])]
    pil_images = [Image.fromarray(img) for img in pil_images]

    # Calculate total height and max width for the stitched image
    total_height = sum(img.height for img in pil_images)
    max_width = max(img.width for img in pil_images)

    # Create a blank canvas for the stitched image
    stitched_image = Image.new("RGB", (max_width, total_height))

    # Paste each image into the stitched image
    y_offset = 0
    for img in pil_images:
        stitched_image.paste(img, (0, y_offset))
        y_offset += img.height

    # Save the stitched image for later concatenation
    stitched_path = os.path.join(output_dir, "stitched_image.png")
    stitched_image.save(stitched_path)

    for region_idx in range(num_regions):
        # Collect all tiles for this region
        region_images = []
        for tile_idx in range(num_tiles):
            mask_idx = region_idx * num_tiles + tile_idx
            region_mask = (masks[mask_idx] * 255).astype(np.uint8)  # Convert mask to [0, 255]
            region_pil = Image.fromarray(region_mask)
            region_images.append(region_pil)

        # Concatenate all tiles for this region vertically
        total_height = sum(region.height for region in region_images)
        max_width = max(region.width for region in region_images)

        concatenated_regions = Image.new("L", (max_width, total_height))  # Create a grayscale canvas
        y_offset = 0
        for region in region_images:
            concatenated_regions.paste(region, (0, y_offset))
            y_offset += region.height

        # Convert the concatenated regions to RGB to match the stitched image
        concatenated_regions_rgb = concatenated_regions.convert("RGB")

        # Horizontally concatenate the stitched image and the concatenated regions
        combined_width = stitched_image.width + concatenated_regions_rgb.width
        combined_height = max(stitched_image.height, concatenated_regions_rgb.height)
        combined_image = Image.new("RGB", (combined_width, combined_height))
        combined_image.paste(stitched_image, (0, 0))
        combined_image.paste(concatenated_regions_rgb, (stitched_image.width, 0))

        # Save the horizontally concatenated image
        output_path = os.path.join(output_dir, f"region_{region_idx+1}_combined.png")
        combined_image.save(output_path)

    import sys

    sys.exit()
