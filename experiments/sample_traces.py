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
from utils import load_traces, bootstrap
from segmenter import Step, segment

config = toml.load("config.toml")
pattern = re.compile(r"^\s*(?:assistant:?|(?:ssistant|sistant|istant|stant):)\s*", re.IGNORECASE)

def parse_arguments():
    model_variants = config["LLM"]["qwen3_8B"]["variants"]
    eval_datasets  = config["evals"]["datasets"]

    parser = argparse.ArgumentParser(description="Generate math reasoning traces.")
    parser.add_argument("checkpoint",       type = str,   choices = list(model_variants.keys()))
    parser.add_argument("--dataset",        nargs = "+",  type = str,     required = True,  choices = list(eval_datasets.keys()))
    parser.add_argument("--mode",           type = str,   choices = ["NATURAL", "STRAT"])
    parser.add_argument("--number",         type = int,   default = 3,    help = "Number of rollouts to sample per question.")
    parser.add_argument("--output-dir",     type = Path,  default = Path("outputs"),)
    args = parser.parse_args()
    args.checkpoint = Path(model_variants[args.checkpoint])
    if not args.checkpoint.exists(): parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    return args

def trace_selector(rollouts, args) -> dict:
    match args.mode:
        case "NATURAL":
            select_length = min(args.number, len(rollouts))
            selected = np.random.choice(rollouts, select_length, replace = False).tolist()
            return selected
        case "STRAT":
            by_type = defaultdict(list)
            classify  = lambda rollout : "EXACT" if rollout["type"] == "NEAR" and rollout["correct"] else "NEAR" if rollout["type"] == "NEAR" else "FAR"
            for rollout in rollouts: by_type[classify(rollout)].append(rollout)
            if len(by_type) != 3: return None
            select_length = min(args.number//3, min([len(vals) for vals in by_type.values()]))
            selected = []
            for rolls in by_type.values():
                selected.extend(np.random.choice(rolls, select_length, replace = False).tolist())
            return selected
        case _:
            raise ValueError("This should be literally impossible.")

def trace_processor(trace):
    response = trace["response"]
    response = pattern.sub("", response, count=1)
    segments = segment(response)
    segs = [[seg.text, seg.start, seg.end] for seg in segments]
    output = trace.copy()
    output["segments"] = segs
    return output

def main():
    args = parse_arguments()
    for dataset in args.dataset:
        trace_file = args.output_dir / f"MoreTraces_{args.checkpoint.name}_{dataset}.jsonl"
        output_file = args.output_dir / f"SamplesToEvaluate_{args.mode}_{args.checkpoint.name}_{dataset}.jsonl"
        if not trace_file.exists(): raise ValueError(f"{trace_file} does not exists! Generate it first.")
        if output_file.exists(): continue
        selected_traces = []
        traces = load_traces(trace_file)
        by_question = defaultdict(list)
        for trace in traces: by_question[trace["question"]].append(trace)
        for _, rollouts in by_question.items():
            selected = trace_selector(rollouts, args)
            if selected is not None: selected_traces.extend(selected)
        if not selected_traces: continue      # Nothing to do!
        processed = [trace_processor(trace) for trace in selected_traces]
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as file:
            for trace in processed:
                file.write(json.dumps(trace, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
