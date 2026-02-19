import argparse
import io
import itertools
import json
import os
import random
import re
from collections import defaultdict

import datasets
import torch
from PIL import Image
from termcolor import colored
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.utils import distributed as dist


def format_question_with_choices(question, options, correct_answer):
    # Label each option with (A), (B), ...
    labeled_options = [f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options)]  # 65 = 'A'

    # Append labeled options to the question
    formatted_question = f"{question} " + "Select from the following choices.\n" + "\n".join(labeled_options)

    # Normalize correct_answer for safe matching
    correct_answer_norm = correct_answer.strip().lower()
    correct_label = None
    for i, opt in enumerate(options):
        if opt.strip().lower() == correct_answer_norm:
            correct_label = f"({chr(65 + i)})"
            break

    return formatted_question, correct_label


def eval_model(args):
    # Device setup
    dist.init()
    world_size, global_rank = dist.size(), dist.rank()
    devices = range(dist.local_rank(), torch.cuda.device_count(), dist.local_size())
    torch.cuda.set_device(devices[0])

    # Load SR-3D model & conversation mode
    model = llava.load(args.model_path, model_base=args.model_base, devices=devices)
    clib.default_conversation = clib.conv_templates[args.conv_mode].copy()

    # Set up generation config
    generation_config = model.default_generation_config
    if args.generation_config is not None:
        generation_config.update(**args.generation_config)

    # Read data list
    data_list = []
    full_data = datasets.load_dataset("array/SAT", split="test")
    data_list = full_data.to_list()
    for idx, instance in enumerate(data_list):
        random.seed(idx)
        random.shuffle(instance["answers"])
        data_list[idx] = instance
    data_list = data_list[global_rank::world_size]

    answer_all = []
    for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
        contents = []

        # prepare image
        for img_data in instance["image_bytes"]:
            if isinstance(img_data["bytes"], bytes):
                image = Image.open(io.BytesIO(img_data["bytes"]))
            else:
                image = img_data  # already a PIL.Image.Image
            contents.append(image)

        # format into multi-choice question
        # shuffle options with seed
        q_formatted, correct_letter = format_question_with_choices(
            instance["question"], instance["answers"], instance["correct_answer"]
        )
        contents.append(q_formatted)

        response = model.generate_content(contents, generation_config=generation_config)
        instance["response"] = response
        answer_all.append(
            {
                "question_type": instance["question_type"],
                "question": q_formatted,
                "answer": correct_letter,
                "response": response,
            }
        )

        print(colored(q_formatted, "red", attrs=["bold"]))
        print(colored(response, "green", attrs=["bold"]))
        print(colored(correct_letter, "blue", attrs=["bold"]))
        print(colored("-" * 100, "yellow", attrs=["bold"]))

    if dist.size() > 1:
        answer_all = dist.all_gather(answer_all)

    if dist.is_main():
        answer_all = list(itertools.chain(*answer_all))
        print(len(answer_all))

        correct_all = []
        for instance in answer_all:
            # Extract first choice letter (A/B/C/D) using regex
            answer_match = re.search(r"\b([A-D])\b", instance["answer"].upper())
            response_match = re.search(r"\b([A-D])\b", instance["response"].upper())

            # Default to incorrect if cannot parse either
            correct = False
            if answer_match and response_match:
                correct = answer_match.group(1) == response_match.group(1)

            instance["correct"] = correct
            correct_all.append(correct)

        # Step 1: Gather correct counts and totals
        counts_by_question_type = defaultdict(lambda: {"correct": 0, "total": 0})
        for instance in answer_all:
            question_type = instance["question_type"]
            counts_by_question_type[question_type]["correct"] += int(instance["correct"])
            counts_by_question_type[question_type]["total"] += 1

        # Step 2: Compute accuracy
        accuracy_by_question_type = {k: v["correct"] / v["total"] for k, v in counts_by_question_type.items()}
        accuracy_by_question_type["average"] = sum(correct_all) / len(correct_all)

        # Step 3: Pretty print
        print("Accuracy by question type:")
        for question_type in counts_by_question_type:
            correct = counts_by_question_type[question_type]["correct"]
            total = counts_by_question_type[question_type]["total"]
            accuracy = correct / total
            print(f"{question_type}: {accuracy * 100:.2f}% ({correct} / {total})")

        # Print mean accuracy
        mean_accuracy = accuracy_by_question_type["average"]
        print(f"Mean Accuracy: {mean_accuracy * 100:.2f}% ({sum(correct_all)} / {len(correct_all)})")

        # save instance to json
        output_dir = os.path.expanduser(args.output_dir)
        os.makedirs(output_dir, exist_ok=True)
        with open(f"{output_dir}/sat_output.json", "w") as f:
            json.dump(answer_all, f, indent=2)
        print(f"Saved sat_output.json to {output_dir}")

        # Save metrics.json for eval CLI: keys must match llava/eval/registry.yaml
        # "metrics" paths (e.g. average -> "average") are read via path.split("/")
        metrics_for_cli = {k: v for k, v in accuracy_by_question_type.items()}
        with open(f"{output_dir}/metrics.json", "w") as f:
            json.dump(metrics_for_cli, f, indent=2)
        print(f"Saved metrics.json to {output_dir}")

        # dist.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    args = parser.parse_args()

    eval_model(args)
