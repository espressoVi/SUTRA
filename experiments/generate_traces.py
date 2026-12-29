#!/usr/bin/env python3
"""
This script samples rollouts from different checkpoints and saves them.
Additionally, it marks them as "NEAR" or "FAR", and attempts retries to sample
more near-miss traces.
"""
import argparse, gc, json, toml
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams
from utils import bootstrap, load_traces, make_llm
from math_utils import MathProcessor, load_questions_and_answers

config = toml.load("config.toml")

SYSTEM_PROMPT = (
    "Solve the following math problem step-by-step. Each step should include "
    "detailed considerations such as analysing questions, summarizing relevant "
    "findings, brainstorming new ideas, verifying the accuracy of the current "
    "steps, etc. The last line of your response should always be of the form "
    "Answer: $\\boxed{x}$ where 'x' is the final answer to the problem."
)

def parse_arguments():
    model_variants = config["LLM"]["qwen3_8B"]["variants"]
    eval_datasets  = config["evals"]["datasets"]

    parser = argparse.ArgumentParser(description="Generate math reasoning traces.")
    parser.add_argument("checkpoint",       type = str,   choices = list(model_variants.keys()))
    parser.add_argument("--dataset",        nargs = "+",  type = str,       required = True,  choices = list(eval_datasets.keys()))
    parser.add_argument("--generate",       type = int,   default = 32,     help = "Number of alternate generations per question.")
    parser.add_argument("--max-len",        type = int,   default = 4096,)
    parser.add_argument("--temperature",    type = float, default = 1.0,)
    parser.add_argument("--top-p",          type = float, default = 1.0,)
    parser.add_argument("--output-dir",     type = Path,  default = Path("outputs"),)
    parser.add_argument("--split",          type = str,   default = "test")
    parser.add_argument("--max-retries",    type=int,     default = 4,      help="Extra sampling rounds for questions with no NEAR miss.")

    args = parser.parse_args()
    args.checkpoint = Path(model_variants[args.checkpoint])
    if not args.checkpoint.exists(): parser.error(f"Checkpoint does not exist: {args.checkpoint}")
    return args

def get_traces(llm, questions, ground_truths, args, output_file):
    generation_config = SamplingParams(
        n                   = args.generate,
        temperature         = args.temperature,
        top_p               = args.top_p,
        max_tokens          = args.max_len,
        skip_special_tokens = True,
    )
    prompt_messages = [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": question},
        ]
        for question in questions
    ]
    all_traces, round0_correct = [], []
    has_near_miss, has_far = [False] * len(questions), [False] * len(questions)
    pending_indices = list(range(len(questions)))
    for round_idx in range(args.max_retries + 1):
        if not pending_indices: break
        batch_prompts = [prompt_messages[i] for i in pending_indices]
        outputs = llm.chat(
            batch_prompts,
            generation_config,
            add_generation_prompt = True,
            chat_template_content_format = "string",
        )
        next_pending = []
        for idx, request_output in zip(pending_indices, outputs):
            question = questions[idx]
            ground_truth = ground_truths[idx]
            prompt_message = prompt_messages[idx]
            for completion in request_output.outputs:
                response = completion.text
                is_correct = args.math.verify(ground_truth, response)
                label = args.math.label(ground_truth, response)
                if label == "NEAR" and not is_correct:
                    has_near_miss[idx] = True
                elif label == "FAR":
                    has_far[idx] = True
                all_traces.append({
                    "prompt": prompt_message,
                    "question": question,
                    "response": response,
                    "ground_truth": ground_truth,
                    "type": label,
                    "correct": is_correct,
                    "round": round_idx,
                })
                if round_idx == 0:
                    round0_correct.append(is_correct)
            if not (has_near_miss[idx] and has_far[idx]):
                next_pending.append(idx)
        print(f"Round {round_idx}: {len(pending_indices) - len(next_pending)}/{len(pending_indices)} questions yielded a NEAR miss.")
        pending_indices = next_pending
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8") as file:
        for trace in all_traces:
            file.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return bootstrap(np.array(round0_correct))

def main():
    args = parse_arguments()
    pending = [
        (dataset, args.output_dir / f"MoreTraces_{args.checkpoint.name}_{dataset}.jsonl")
        for dataset in args.dataset
        if not (args.output_dir / f"MoreTraces_{args.checkpoint.name}_{dataset}.jsonl").exists()
    ]
    if not pending: return # Nothing to do.
    llm = make_llm(model = args.checkpoint, max_model_len = 2 * args.max_len)

    for dataset, output_file in pending:
        args.math = MathProcessor(dataset)
        questions, ground_truths = load_questions_and_answers(
            dataset_name = dataset,
            split = args.split,
            math_processor = args.math,
        )
        evals = get_traces(
            llm,
            questions=questions,
            ground_truths=ground_truths,
            args=args,
            output_file=output_file
        )
        print(f"Accuracy@{dataset} [{args.checkpoint}]: {evals['mean']:.4f} [{evals['ci_lower']:.4f}, {evals['ci_upper']:.4f}]")
    del llm
    gc.collect()

if __name__ == "__main__":
    main()
