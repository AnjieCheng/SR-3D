from dataclasses import dataclass
from typing import Any, Dict, Sequence

import numpy as np
import torch
from transformers import PreTrainedTokenizer

from llava.constants import IGNORE_INDEX
from llava.train.args import DataArguments, TrainingArguments
from llava.utils.logging import logger

__all__ = ["DataCollator"]


@dataclass
class DataCollator:
    tokenizer: PreTrainedTokenizer

    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments):
        super().__init__()
        self.tokenizer = tokenizer
        self.data_args = data_args

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        # Gather everything from the batch
        input_ids, labels, block_lengths, media = [], [], [], {name: [] for name in self.tokenizer.media_tokens}

        if self.data_args.is_svila:
            media["xyz"] = []
            media["xyz_world"] = []

        for instance in instances:
            if isinstance(instance["input_ids"], torch.Tensor):
                input_ids.append(instance["input_ids"])
                labels.append(instance["labels"])
                block_lengths.extend(instance.get("block_lengths", [[0]]))

                # if "image" in instance:
                #     block_length = instance.get("block_lengths", [0])
                #     assert np.sum(block_length) == len(instance.get("image")), f"{block_length}, {len(instance.get('image'))}"

                for name in media:
                    objs = instance.get(name)
                    objs = objs if objs is not None else []
                    media[name].append([obj for obj in objs])

                    # if name == "image":
                    #     assert len([obj for obj in objs]) == np.sum(block_length), f"add {len([obj for obj in objs])} img, blk: {block_length}"

            else:
                # coyo goes here
                input_ids.extend(instance["input_ids"])
                labels.extend(instance["labels"])
                block_lengths.extend(instance.get("block_lengths", [[0]]))

                for name in media:
                    objs = instance.get(name)
                    objs = objs if objs is not None else []
                    media[name].extend(objs)

        batch_size = len(input_ids)

        assert (len(block_lengths) == batch_size, f"{len(block_lengths)}, {batch_size}")

        # Check if the number of media objects matches the number of media tokens
        # for name in media:
        #     for k in range(batch_size):
        #         actual = len(media[name][k])
        #         expected = (input_ids[k] == self.tokenizer.media_token_ids[name]).sum().item()
        #         if actual != expected:
        #             raise ValueError(
        #                 f"Number mismatch between {name} objects and {name} tokens. "
        #                 f"There are {expected} {name} tokens but {actual} {name} objects."
        #             )

        # Batchify the inputs
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels,
            batch_first=True,
            padding_value=IGNORE_INDEX,
        )
        input_ids = input_ids[:, : self.tokenizer.model_max_length]
        labels = labels[:, : self.tokenizer.model_max_length]
        attention_mask = input_ids.ne(self.tokenizer.pad_token_id)

        # flatten medias
        images_per_sample = []
        flattened_block_lengths = []
        for name in media:
            objects = []
            # ------------
            for k in range(batch_size):
                # Truncate media objects if necessary, use image token to count for all (image, mask, xyz)
                actual = len(media[name][k])
                expected = (input_ids[k] == self.tokenizer.media_token_ids["image"]).sum().item()
                if actual > expected and name not in ["box3d"]:
                    logger.warning(f"Truncating the number of {name} objects from {actual} to {expected}")
                    media[name][k] = media[name][k][:expected]
                    if name == "image":
                        block_lengths[k] = block_lengths[k][:expected]

                # flatten objects
                objects.extend(media[name][k])
                # print(block_lengths)
                if name == "image":
                    flattened_block_lengths.extend(block_lengths[k])
                    images_per_sample.append(np.sum(block_lengths[k]))
            # ------------
            media[name] = objects

        block_sizes = []
        for instance in instances:
            block_sizes.extend(instance.get("block_sizes", [None]))

        num_masks = []
        for instance in instances:
            num_masks.extend(instance.get("num_masks"))

        add_pe = []
        for instance in instances:
            add_pe.extend(instance.get("add_pe"))

        assert np.sum(flattened_block_lengths) == len(
            media["image"]
        ), f"{np.sum(flattened_block_lengths)}, {len(media['image'])}"

        # num_tiles = []
        # for instance in instances:
        #     num_tiles.extend(instance.get("num_tiles", [None]))

        return {
            "input_ids": input_ids,
            "media": media,
            "media_config": {
                "image": {
                    "block_sizes": block_sizes,
                    "block_lengths": flattened_block_lengths,
                    "images_per_sample": images_per_sample,
                    "add_pe": add_pe,
                },
                "video": {},
                "mask": {"num_masks": num_masks},
            },
            "labels": labels,
            "attention_mask": attention_mask,
        }
