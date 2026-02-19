import argparse
import json
import os
import re
import string
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import openai
from tqdm import tqdm


def replace_masks(text):
    count = 0

    def replacer(match):
        nonlocal count
        replacement = f"Region [{count}]"
        count += 1
        return replacement

    return re.sub(r"<mask>", replacer, text)


def evaluate_qual_question(question, answer, response, category):

    if "choice" in category:
        prompt_cat = "choice"
    else:
        prompt_cat = category
    example_path = Path(f"./scripts/srgpt/eval/prompt_templates/{prompt_cat}.txt")
    with example_path.open("r") as f:
        examples = f.read().strip()

    prompt = f"""
You should help me to evaluate the response given the question and the correct answer.
To mark a response, you should output a single integer between 0 and 1.
1 means that the response perfectly matches the answer.
0 means that the response is completely different from the answer.
The output should be in JSON format.

"""

    post_fix = f"""

Your Turn:
Question: {question}
Answer: {answer}
Response: {response}
    """

    content = prompt + examples.format(question=question) + post_fix.format(question, answer, response)
    client = openai
    response = client.chat.completions.create(
        model="gpt-4o-2024-08-06",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": "You are a helpful assistant designed to output JSON."},
            {"role": "user", "content": content},
        ],
    )
    json_response = json.loads(response.choices[0].message.content)["your_mark"]
    return json_response


def extract_number(text):
    match = re.search(r"\[(\d+)\]", text)
    return int(match.group(1)) if match else None


def parse_measurement(string: str):
    unit_mapping = {
        "meters": "meter",
        "meter": "meter",
        "metre": "meter",
        "metres": "meter",
        "centimeters": "centimeter",
        "centimeter": "centimeter",
        "cm": "centimeter",
        "feet": "feet",
        "foot": "feet",
        "ft": "feet",
        "inch": "inch",
        "inches": "inch",
        "in": "inch",
        "mm": "mm",
    }

    # Use regex to extract value and unit together
    pattern = re.compile(r"(\d+\.\d+|\d+)\s*([a-zA-Z]+)")
    matches = pattern.findall(string)

    for value, unit in matches:
        clean_unit = re.sub(r"[^a-zA-Z]", "", unit).lower()
        if clean_unit in unit_mapping:
            return float(value), unit_mapping[clean_unit]

    return None, None  # Return None if no valid measurement is found


def get_multiplier(unit):

    unit = unit.lower()
    if unit in ["meters", "meter", "m", "metre", "metres"]:
        multiplier = 100
    elif unit in ["centimeters", "centimeter", "cm"]:
        multiplier = 1
    elif unit in ["feet", "foot", "ft"]:
        multiplier = 30.48
    elif unit in ["inch", "inches", "in"]:
        multiplier = 2.54
    elif unit in ["mm"]:
        multiplier = 0.1
    else:
        # raise ValueError(f"Unknown unit: {unit}")
        print(f"Unknown unit: {unit}")
        multiplier = 1

    return multiplier


def compute_sr3dbench_metrics(data):
    """Compute SR3D-Bench metrics from a list of prediction dicts.

    Each item should contain:
      - type
      - question
      - gt_response
      - pred_response
    """
    results_dict = defaultdict(list)
    for item in tqdm(data, total=len(data)):
        category = item["question_type"]
        if category in ["multi_closer", "multi_vg"]:
            success = extract_number(item["pred_response"]) == extract_number(item["gt_response"])
            results_dict[category].append(success)
            item["score"] = int(success)
        elif category in ["width_data", "height_data", "distance_data"]:
            pred_value, pred_unit = parse_measurement(item["pred_response"])
            gt_value, gt_unit = parse_measurement(item["gt_response"])

            if pred_value is not None and pred_unit is not None and pred_value > 0 and gt_value > 0:
                pred_value_in_cms = pred_value * get_multiplier(pred_unit)
                gt_value_in_cms = gt_value * get_multiplier(gt_unit)
                success = max(pred_value_in_cms / gt_value_in_cms, gt_value_in_cms / pred_value_in_cms) < 2
                print(
                    f"[{success}] GT: {gt_value} {gt_unit} ({gt_value_in_cms} cm) / Pred: {pred_value} {pred_unit} ({pred_value_in_cms} cm)"
                )
            else:
                success = 0
            results_dict[category].append(success)
            item["score"] = int(success)
        else:
            gpt_evaluation = evaluate_qual_question(
                question=replace_masks(item["question"]),
                answer=item["gt_response"],
                response=item["pred_response"],
                category=category,
            )
            if gpt_evaluation is None:
                print("Got None from evaluation")
                success = 0
            else:
                success = gpt_evaluation
            results_dict[category].append(success)
            item["score"] = int(success)

    # Merge specified key groups
    merged_keys = {
        "thin_wide": ["thin_predicate", "wide_predicate"],
        "tall_short": ["tall_predicate", "short_predicate", "tall_choice", "short_choice"],
        "big_small": ["big_predicate", "small_predicate"],
    }

    # Create a new dictionary with merged values
    merged_dict = {}
    for merged_key, keys in merged_keys.items():
        merged_values = []
        for key in keys:
            if key in results_dict:
                merged_values.extend(results_dict[key])
        if merged_values:
            merged_dict[merged_key] = merged_values

    # Add non-merged keys to the new dictionary
    for key, values in results_dict.items():
        if key not in sum(merged_keys.values(), []):  # Exclude merged keys
            merged_dict[key] = values

    average_scores = {key: sum(values) / len(values) for key, values in merged_dict.items()}
    list_lengths = {key: len(values) for key, values in merged_dict.items()}
    total_length = sum(list_lengths.values())

    output_data = {
        "average_scores": average_scores,
        "list_lengths": list_lengths,
        "total_length": total_length,
    }
    return output_data


def main(args):
    with open(args.input_file) as f:
        data = [json.loads(line.strip()) for line in f.readlines()]

    output_data = compute_sr3dbench_metrics(data)

    # Print results
    for key, avg in output_data["average_scores"].items():
        print(f"{key}: {avg:.4f} (length: {output_data['list_lengths'][key]})")
    print(f"Total length: {output_data['total_length']}")

    with open(args.output_file, "w") as f:
        json.dump(output_data, f, indent=4)
    print(f"Results saved to {args.output_file}")

    score_list_path = os.path.join(os.path.dirname(args.output_file), "score_list.json")
    with open(score_list_path, "w") as f:
        json.dump(data, f, indent=4)  # `indent=4` makes it pretty-printed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, default="results/scanqa/val_lora.jsonl")
    parser.add_argument("--output-file", type=str, default="results")
    parser.add_argument("-n", type=int, default=-1)
    args = parser.parse_args()

    main(args)
