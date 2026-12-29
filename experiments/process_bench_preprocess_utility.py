#!/usr/bin/env python3
"""
This script samples from the rollouts generated and saves a set of traces for
use with process reward models (PRMs) or judge models. The traces are segmented
into steps for evaluation.
"""
import argparse, gc, json, toml, re
from pathlib import Path
from collections import defaultdict
import numpy as np
from datasets import load_dataset

config = toml.load("config.toml")

def parse_arguments():
    parser = argparse.ArgumentParser(description="Generate math reasoning traces.")
    parser.add_argument("--input_dir",    type = Path,    default = Path(config["evals"]["process_bench"]["input_path"]))
    parser.add_argument("--split",        type = str,     default = "math")
    parser.add_argument("--output",       type = Path,    default = Path(config["evals"]["process_bench"]["output_path"]))
    args = parser.parse_args()
    if not args.input_dir.exists(): parser.error(f"Dataset does not exist: {args.input_dir}")
    return args

def main():
    args = parse_arguments()
    if args.output.exists(): return
    dataset = load_dataset(str(args.input_dir))[args.split]
    dataset = [
        {
            "unique_id":    entry["id"],
            "question":     entry["problem"],
            "segments":     [[step, 0, 0] for step in entry["steps"]],
            "ground_truth": "correct" if entry["final_answer_correct"] else "incorrect",
            "label":        entry["label"],
        }
        for entry in dataset
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for trace in dataset:
            file.write(json.dumps(trace, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
