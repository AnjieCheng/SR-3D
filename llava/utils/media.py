import glob
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np
import PIL
import PIL.Image
import requests
from transformers import PretrainedConfig

from llava.constants import MEDIA_TOKENS, MEDIA_TOKENS_RESERVED
from llava.media import Box3D, Depth, GTDepth, Image, Mask, OBox3DMask, PointMap, PointMapNorm, Video
from llava.utils import make_list
from llava.utils.logging import logger

__all__ = ["extract_media"]


def _extract_image(image: Union[Image, PIL.Image.Image]) -> PIL.Image.Image:
    if isinstance(image, Image):
        if image.path.startswith("http://") or image.path.startswith("https://"):
            image = PIL.Image.open(requests.get(image.path, stream=True).raw)
        else:
            image = PIL.Image.open(image.path)
    return image


def _load_video(video_path: str, *, num_frames: int) -> List[PIL.Image.Image]:
    # Load video frames from a directory
    if os.path.isdir(video_path):
        frame_paths = sorted(glob.glob(os.path.join(video_path, "*")))
        indices = np.round(np.linspace(0, len(frame_paths) - 1, num_frames)).astype(int)
        return [PIL.Image.open(frame_paths[index]) for index in indices]

    # Load video frames from a video file
    vidcap = cv2.VideoCapture(video_path)

    # Find the last frame as frame count might not be accurate
    frame_count = int(vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
    while frame_count > 0:
        vidcap.set(cv2.CAP_PROP_POS_FRAMES, frame_count - 1)
        if vidcap.grab():
            break
        frame_count -= 1
    else:
        raise ValueError(f"Video '{video_path}' has no frames.")

    # Extract frames uniformly
    indices = np.round(np.linspace(0, frame_count - 1, num_frames)).astype(int)
    frames = {}
    for index in indices:
        if index in frames:
            continue
        vidcap.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = vidcap.read()
        if not success:
            logger.warning(f"Failed to read frame {index} from video '{video_path}'. Skipped.")
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames[index] = PIL.Image.fromarray(frame)
    return [frames[index] for index in indices if index in frames]


def _extract_video(video: Video, config: PretrainedConfig) -> List[PIL.Image.Image]:
    num_frames = config.num_video_frames
    if getattr(config, "fps") != 0:
        logger.warning("Extracting frames from video with specified FPS is not supported yet. Ignored.")

    frames = _load_video(video.path, num_frames=num_frames)
    return frames


def _extract_depth(depth: Union[Depth, PIL.Image.Image]) -> np.ndarray:
    if isinstance(depth, Depth):
        if depth.path.startswith("http://") or depth.path.startswith("https://"):
            depth = PIL.Image.open(requests.get(depth.path, stream=True).raw)
        else:
            depth = PIL.Image.open(depth.path)
    return depth


def _extract_gt_depth(depth: GTDepth) -> Dict:
    if isinstance(depth, GTDepth):
        if depth.raw_depth is None:
            if depth.path.startswith("http://") or depth.path.startswith("https://"):
                depth.raw_depth = PIL.Image.open(requests.get(depth.path, stream=True).raw)
            else:
                depth.raw_depth = PIL.Image.open(depth.path)
    else:
        raise TypeError(f"_extract_gt_depth must take GTDepth type, but get {type(depth)} instead.")
    return depth


def extract_media(
    messages: List[Dict[str, Any]],
    config: Optional[PretrainedConfig] = None,
    draft: bool = False,
) -> Dict[str, List[Any]]:
    media = defaultdict(list)
    for message in messages:
        text = ""
        for part in make_list(message["value"]):
            if isinstance(part, str):
                for token in MEDIA_TOKENS.values():
                    # NOTE(anjie): keep <mask> tokens
                    if token in part and token not in MEDIA_TOKENS_RESERVED.values():
                        logger.warning(f"Media token '{token}' found in text: '{part}'. Removed.")
                        part = part.replace(token, "").strip()
                text += part
            elif isinstance(part, (Image, PIL.Image.Image)):
                if draft:
                    media["image"].append(part)
                else:
                    media["image"].append(_extract_image(part))
                text += MEDIA_TOKENS["image"]
            elif isinstance(part, Video):
                if draft:
                    media["video"].append(part)
                else:
                    media["video"].append(_extract_video(part, config))
                text += MEDIA_TOKENS["image"] * (config.num_video_frames)
            elif isinstance(part, Depth):
                if draft:
                    media["depth"].append(part)
                else:
                    media["depth"].append(_extract_depth(part))
            elif isinstance(part, GTDepth):
                if draft:
                    media["gt_depth"].append(part)
                else:
                    media["gt_depth"].append(_extract_gt_depth(part))
            elif isinstance(part, Mask):
                if draft:
                    media["mask"].append(part)
                else:
                    # NOTE(anjie): mask already extracted and stored inside json, no need to extract here
                    media["mask"].append(part)
            elif isinstance(part, PointMap):
                if draft:
                    media["pointmap"].append(part)
                else:
                    media["pointmap"].append(part.content)
            elif isinstance(part, PointMapNorm):
                if draft:
                    media["pointmap_norm"].append(part)
                else:
                    media["pointmap_norm"].append(part.content)
            elif isinstance(part, OBox3DMask):
                if draft:
                    media["obox3dmask"].append(part)
                else:
                    media["obox3dmask"].append(part.content)
            else:
                raise ValueError(f"Unsupported prompt part type: {type(part)}")
        message["value"] = text
    return media
