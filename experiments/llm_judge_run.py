#!/usr/bin/env python3
"""
Runs an LLM judge over segmented reasoning traces produced by sample_traces.py
to localize mathematical/logical errors at the step level.
python llm_judge_run.py base --dataset math500 --mode STRAT --judge judge_model
"""
import argparse, gc, json, re, toml
from pathlib import Path
from vllm import SamplingParams
from utils import load_traces, make_llm

config = toml.load("config.toml")

JUDGE_SYSTEM_PROMPT = (
    "# Identity\n"
    "You are a strict mathematical reasoning verifier. You will be given a math "
    "problem, its known ground-truth final answer, a prefix of previous solution "
    "steps, and the CURRENT STEP to evaluate.\n\n"
    "Your job is to determine whether the CURRENT STEP contains a concrete "
    "mathematical, algebraic, or logical error (e.g., wrong calculation, invalid "
    "inference, misapplied theorem, dropped sign/factor, false claim, or "
    "unjustified guess of a numerical answer).\n\n"
    "# Instruction\n"
    "* Mark CORRECT if the step is mathematically valid, OR if it is benign "
    "meta-commentary, restating the problem, planning, section headers, or "
    "harmless meandering/backtracking without a false mathematical claim.\n"
    "* Mark INCORRECT only if the step introduces an actual error in reasoning, "
    "computation, or conclusion.\n"
    "* Evaluate ONLY the CURRENT STEP given the preceding context; do not flag "
    "errors that already happened in earlier steps unless this step repeats or "
    "commits a new error.\n\n"
    "Respond with a brief explanation, followed on the final line by exactly one of:\n"
    "VERDICT: CORRECT\n"
    "VERDICT: INCORRECT"
)
VERDICT_RE = re.compile(r"VERDICT:\s*(CORRECT|INCORRECT)\b", re.IGNORECASE)


def parse_arguments():
    model_variants = config["LLM"]["qwen3_8B"]["variants"]
    eval_datasets  = config["evals"]["datasets"]
    judges         = config["judges"]
    parser = argparse.ArgumentParser(description="Evaluate segmented math traces with an LLM judge.")
    parser.add_argument("checkpoint",       type = str,   choices = list(model_variants.keys()))
    parser.add_argument("--dataset",        nargs = "+",  type = str,       required = True, choices = list(eval_datasets.keys()))
    parser.add_argument("--mode",           type = str,   required = True,  choices = ["NATURAL", "STRAT"])
    parser.add_argument("--judge",          type = str,   required = True,  choices = judges.keys())
    parser.add_argument("--max-model-len",  type = int,   default = 12288)
    parser.add_argument("--max-tokens",     type = int,   default = 4096)
    parser.add_argument("--output-dir",     type = Path,  default = Path("outputs"))
    args = parser.parse_args()
    args.checkpoint = Path(model_variants[args.checkpoint])
    args.judge_model = Path(config["judges"][args.judge])
    if not args.judge_model.exists(): parser.error(f"Judge checkpoint does not exist: {args.judge_model}")
    return args

def build_judge_messages(question: str, ground_truth: str, prev_steps: list[str], current_step: str) -> list[dict]:
    """
    Keep System + Problem + Ground Truth + Previous Steps at the front so vLLM's
    automatic prefix caching reuses the KV cache across consecutive steps of the
    same trace.
    """
    prefix_block = "\n\n".join(prev_steps) if prev_steps else "(None)"
    user_content = (
        f"# Problem\n\n{question}\n\n"
        f"# Reference Final Answer\n\n{ground_truth}\n\n"
        f"___\n"
        f"# Previous Steps\n\n{prefix_block}\n"
        f"___\n"
        f"# Current Step to Evaluate\n\n{current_step}"
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]

def parse_verdict(texts: list[str]) -> int | float | None:
    votes = []
    for text in texts:
        matches = VERDICT_RE.findall(text)
        if matches: votes.append(1 if matches[-1].upper() == "CORRECT" else 0)
    if not votes: return None
    total, half = sum(votes), len(votes) / 2
    return 1 if total > half else 0 if total < half else 0.5

def judge_traces(llm, traces, args):
    sampling_params = SamplingParams(
        n                   = 3,
        temperature         = 0.6,
        top_p               = 0.95,
        max_tokens          = args.max_tokens,
        skip_special_tokens = True,
    )
    all_prompts, index_map = [], [] # (trace_idx, seg_idx)
    for trace_idx, trace in enumerate(traces):
        segments = trace.get("segments", [])
        prev_texts = []
        for seg_idx, (seg_text, _, _) in enumerate(segments):
            all_prompts.append(
                build_judge_messages(
                    question=trace["question"],
                    ground_truth=trace["ground_truth"],
                    prev_steps=prev_texts,
                    current_step=seg_text,
                )
            )
            index_map.append((trace_idx, seg_idx))
            prev_texts.append(seg_text)
    outputs = llm.chat(
        all_prompts,
        sampling_params,
        add_generation_prompt=True,
        chat_template_content_format="string",
    )
    judgments_per_trace = [[] for _ in traces]
    for (trace_idx, seg_idx), request_output in zip(index_map, outputs):
        seg_text, start, end = traces[trace_idx]["segments"][seg_idx]
        raw_responses = [x.text.strip() for x in request_output.outputs]
        score = parse_verdict(raw_responses)
        judgments_per_trace[trace_idx].append({
            "step_idx": seg_idx,
            "segment": seg_text,
            "start": start,
            "end": end,
            "score": score,
        })
    results = []
    for trace, step_judgments in zip(traces, judgments_per_trace):
        total_len = step_judgments[-1]["end"] if step_judgments else 0
        error_positions = (
            [
                0.5 * (j["start"] + j["end"]) / total_len
                for j in step_judgments
                if j["score"] == 0
            ]
            if total_len > 0
            else []
        )
        out = trace.copy()
        out["judge_model"] = args.judge
        out["error_positions"] = error_positions   # all normalized error midpoints
        out["judgments"] = step_judgments
        results.append(out)
    return results

def main():
    args = parse_arguments()
    pending = []
    for dataset in args.dataset:
        input_file  = args.output_dir / f"SamplesToEvaluate_{args.mode}_{args.checkpoint.name}_{dataset}.jsonl"
        output_file = args.output_dir / f"Judged_{args.mode}_{args.judge}_{args.checkpoint.name}_{dataset}.jsonl"
        if not input_file.exists(): raise FileNotFoundError(f"{input_file} does not exist! Run sample_traces.py first.")
        if not output_file.exists(): pending.append((dataset, input_file, output_file))
    if not pending: return
    llm = make_llm(
        model                   = args.judge_model,
        max_model_len           = args.max_model_len,
        tp_size                 = 4,
        enable_prefix_caching   = True,
    )

    for dataset, input_file, output_file in pending:
        traces = load_traces(input_file)
        if not traces: continue
        judged = judge_traces(llm, traces, args)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as file:
            for item in judged:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")
        n_steps = sum(len(t["judgments"]) for t in judged)
        n_err   = sum(1 for t in judged for j in t["judgments"] if j["score"] == 0)
        n_none  = sum(1 for t in judged for j in t["judgments"] if j["score"] is None)
        print(f"[{dataset}] Judged {len(judged)} traces ({n_steps} steps): {n_err} incorrect, {n_none} unparsed -> {output_file}")
    del llm
    gc.collect()

if __name__ == "__main__":
    main()
