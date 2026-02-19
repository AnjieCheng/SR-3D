import argparse
import itertools
import json
import os
from collections import defaultdict

import PIL
import torch
from datasets import load_dataset
from termcolor import colored
from tqdm import tqdm

import llava
from llava import conversation as clib
from llava.data.builder import DATASETS
from llava.utils import distributed as dist
from llava.utils.logging import logger


def analyze_answer(d, gpt_answer):
    try:
        all_choices = d["choices"]
        intersect = list(set(all_choices).intersection(set(gpt_answer.split())))
        intersect_last = list(set(all_choices).intersection(set(gpt_answer.split("\n\n")[-1].split())))
        if gpt_answer in ["A", "B", "C", "D", "E"]:
            prediction = "(" + gpt_answer + ")"
        elif gpt_answer in ["(A)", "(B)", "(C)", "(D)", "(E)"]:
            prediction = gpt_answer
        else:
            if len(intersect_last) == 1:
                intersect = intersect_last
                gpt_answer = gpt_answer.split("\n\n")[-1]
            prediction = intersect[0]
        return prediction
    except Exception as e:
        pass


def eval_prediction(val_results, args):
    """val_results: dict idx -> {"prediction": ..., "answer": ...} (gold answer in "answer")."""
    accu_by_task = {}
    task_numbers = {}
    errors = {}
    for task_name in args.subtasks:
        accu_by_task[task_name] = 0
        task_numbers[task_name] = 0
        errors[task_name] = []
    for idx, entry in val_results.items():
        gold_answer = entry["answer"]
        prediction = entry["prediction"]
        task = "_".join(idx.split("val")[1][1:].split("_")[:-1])
        task_numbers[task] += 1
        if prediction == gold_answer:
            accu_by_task[task] += 1
        else:
            errors[task].append(idx)

    average_accu = 0
    for task in args.subtasks:
        accu_by_task[task] = accu_by_task[task] / task_numbers[task]
        average_accu += accu_by_task[task]
    average_accu = average_accu / len(args.subtasks)
    accu_by_task["Total"] = average_accu
    print(f"Average Accuracy on BLINK split val over all tasks is {round(100 * average_accu, 2)}%")
    return accu_by_task


def load_prompt(d):
    images = []
    for k in ["image_1", "image_2", "image_3", "image_4"]:
        if k in d and d[k]:
            images.append(d[k])
    prompt = d["prompt"]
    return images, prompt


def build_dataset(data):
    output_d = []
    for orig_d in data:
        idx = orig_d["idx"]
        gold_answer = orig_d["answer"]
        all_choices = ["(A)", "(B)", "(C)", "(D)", "(E)"][: len(orig_d["choices"])]
        image_paths, question = load_prompt(orig_d)
        output_d.append(
            {
                "idx": idx,
                "images": image_paths,
                "question": question,
                "answer": gold_answer,
                "choices": all_choices,
            }
        )
    return output_d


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

    results = {}
    for task_name in args.subtasks:
        output_path = os.path.join(args.output_dir, "predictions", f"{task_name.replace(' ', '_')}.json")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        if not os.path.exists(output_path):
            outputs = []
            data = load_dataset("BLINK-Benchmark/BLINK", task_name)[args.split]
            data_list = build_dataset(data)[global_rank::world_size]

            for instance in tqdm(data_list, total=len(data_list), disable=global_rank != 0):
                contents = []
                for image in instance["images"]:
                    contents.append(image)

                contents.append(instance["question"])
                response = model.generate_content(contents, generation_config=generation_config)
                print(colored(instance["question"], "red", attrs=["bold"]))
                print(colored(response, "green", attrs=["bold"]))
                print(colored(instance["answer"], "blue", attrs=["bold"]))
                print(colored("-" * 100, "yellow", attrs=["bold"]))

                prediction = analyze_answer(instance, response)
                outputs.append(
                    {
                        "idx": instance["idx"],
                        "answer": instance["answer"],
                        "full_prediction": response,
                        "prediction": prediction,
                    }
                )

            # Wait for all processes to finish
            dist.barrier()
            if dist.size() > 1:
                outputs = dist.all_gather(outputs)
                if dist.is_main():
                    outputs = list(itertools.chain(*outputs))

                    json.dump(outputs, open(output_path, "w"), indent=4)
                    print(f"Saved {output_path}")

                    for entry in outputs:
                        results[entry["idx"]] = {"prediction": entry["prediction"], "answer": entry["answer"]}

        else:
            print(f"Loading {output_path}")
            outputs = json.load(open(output_path))
            for entry in outputs:
                results[entry["idx"]] = {"prediction": entry["prediction"], "answer": entry["answer"]}

        dist.barrier()
        if dist.size() > 1 and dist.is_main():
            results_save_path = f"{args.output_dir}/{args.split}_predictions.json"
            json.dump(results, open(results_save_path, "w"), indent=4)
            print(f"Saved {results_save_path}")

            if args.split == "val":
                accu_by_task = eval_prediction(results, args)
                logger.info(f"Metrics: {accu_by_task}")

                # save accu_by_task to json
                accu_by_task_save_path = f"{args.output_dir}/metrics.json"
                lowercase_accu_by_task = {k.lower(): v for k, v in accu_by_task.items()}
                json.dump(lowercase_accu_by_task, open(accu_by_task_save_path, "w"), indent=2)
                print(f"Saved {accu_by_task_save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        type=str,
    )
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--generation-config", type=json.loads)
    parser.add_argument(
        "--output-dir",
        type=str,
    )
    parser.add_argument("--conv-mode", type=str, default="auto")
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--split", type=str, default="val")
    args = parser.parse_args()

    args.subtasks = [
        # "Art_Style",
        # "Functional_Correspondence",
        # "Multi-view_Reasoning",
        # "Relative_Reflectance",
        # "Visual_Correspondence",
        # "Counting",
        # "IQ_Test",
        # "Object_Localization",
        # "Semantic_Correspondence",
        # "Visual_Similarity",
        # "Forensic_Detection",
        # "Jigsaw",
        # "Relative_Depth",
        "Spatial_Relation",
    ]

    eval_model(args)
