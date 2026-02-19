import argparse
import json
import os
import re
import string
from collections import defaultdict
from functools import partial

import numpy as np

NUM_WORDS = {
    "0": "zero",
    "none": "zero",  # mapping "none" → zero
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
    "23": "twenty-three",
}

# Build reverse mapping
WORD_NUMS = {v: k for k, v in NUM_WORDS.items()}


def replace_numbers(text: str, to_words=True) -> str:
    """
    Replace digits ↔ words in the given text.
    :param text: Input string
    :param to_words: True for digits→words, False for words→digits
    """
    mapping = NUM_WORDS if to_words else WORD_NUMS
    for k, v in mapping.items():
        pattern = r"\b" + re.escape(k) + r"\b"
        text = re.sub(pattern, v, text, flags=re.IGNORECASE)
    return text


METRICS_FOR_MCA = {
    "accuracy": "exact_match",
}

METRICS_FOR_NA = {
    "MRA:.5:.95:.05": "partial(mean_relative_accuracy, start=.5, end=.95, interval=.05)",
}


def abs_dist_norm(pred, target):
    return abs(pred - target) / target


def mean_relative_accuracy(pred, target, start, end, interval):
    num_pts = (end - start) / interval + 2
    conf_intervs = np.linspace(start, end, int(num_pts))
    accuracy = abs_dist_norm(pred, target) <= 1 - conf_intervs
    return accuracy.mean()


WORST_CASE_FOR_METRICS = {
    "accuracy": 0.0,
    "MRA:.5:.95:.05": 0.0,
}

MCA_QUESTION_TYPES = [
    "object_rel_direction_easy",
    "object_rel_direction_medium",
    "object_rel_direction_hard",
    "object_rel_distance",
    "route_planning",
    "obj_appearance_order",
]
NA_QUESTION_TYPES = [
    "object_abs_distance",
    "object_counting",
    "object_size_estimation",
    "room_size_estimation",
]


def to_float(pred):
    try:
        pred = float(pred)
    except BaseException as e:
        pred = None
    return pred


def fuzzy_matching(pred):
    return pred.split(" ")[0].rstrip(".").strip()


def match_label(options, target):
    for option in options:
        if target in option:
            return option.split(".")[0]  # Extract the letter before the period
    return ""  # Return empty if no match is found


def exact_match(pred, target):
    return 1.0 if pred.lower() == target.lower() else 0.0


def compute_vsibench_metrics(data):
    """Compute VSI-Bench metrics from a list of prediction dicts.

    Each item should contain at least:
      - question_type
      - pred_response (string)
      - gt_response (string or numeric-as-string)
    """
    # Annotate per-item metrics
    for item in data:
        qtype = item["question_type"]
        pred = str(item.get("pred_response", ""))
        gt = str(item.get("gt_response", ""))

        if qtype in MCA_QUESTION_TYPES:
            try:
                answer_match = re.search(r"\b([A-D])\b", gt.upper())
                response_match = re.search(r"\b([A-D])\b", pred.upper())
                item["accuracy"] = (
                    1.0
                    if (answer_match and response_match and answer_match.group(1) == response_match.group(1))
                    else 0.0
                )
            except Exception:
                item["accuracy"] = WORST_CASE_FOR_METRICS["accuracy"]

        elif qtype in NA_QUESTION_TYPES:
            if qtype == "object_counting" and not pred.isdigit():
                pred = replace_numbers(pred, to_words=False)
                item["pred_response"] = pred
            try:
                item["MRA:.5:.95:.05"] = mean_relative_accuracy(
                    to_float(fuzzy_matching(pred)), to_float(gt), start=0.5, end=0.95, interval=0.05
                )
            except Exception:
                item["MRA:.5:.95:.05"] = WORST_CASE_FOR_METRICS["MRA:.5:.95:.05"]
        else:
            raise ValueError(f"Unknown question type: {qtype}")

    # Aggregate
    by_type = defaultdict(list)
    for item in data:
        by_type[item["question_type"]].append(item)

    output = {"count": len(data)}
    for qtype, items in by_type.items():
        if qtype in MCA_QUESTION_TYPES:
            output[f"{qtype}_accuracy"] = float(np.mean([it.get("accuracy", 0.0) for it in items]))
        elif qtype in NA_QUESTION_TYPES:
            output[f"{qtype}_MRA:.5:.95:.05"] = float(np.mean([it.get("MRA:.5:.95:.05", 0.0) for it in items]))

    # Combine rel_direction subtypes into one metric (match original eval script)
    if (
        "object_rel_direction_easy_accuracy" in output
        and "object_rel_direction_medium_accuracy" in output
        and "object_rel_direction_hard_accuracy" in output
    ):
        output["object_rel_direction_accuracy"] = (
            output.pop("object_rel_direction_easy_accuracy")
            + output.pop("object_rel_direction_medium_accuracy")
            + output.pop("object_rel_direction_hard_accuracy")
        ) / 3.0

    # Overall = mean of all metrics except count
    metric_vals = [v for k, v in output.items() if k != "count"]
    output["overall"] = float(np.mean(metric_vals)) if metric_vals else 0.0
    return output


def main(args):
    with open(args.input_file) as f:
        data = [json.loads(line.strip()) for line in f.readlines() if line.strip()]

    output = compute_vsibench_metrics(data)

    with open(args.output_file, "w") as f:
        json.dump(output, f, indent=2)

    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--input-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--output-file", type=str, default="results")
    parser.add_argument("-n", type=int, default=-1)
    args = parser.parse_args()

    main(args)
