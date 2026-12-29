#!/usr/bin/env python3
"""
Validate LLM judges on Qwen/ProcessBench. python eval_processbench.py --judge gemma4_26B
"""
import argparse, json, re, toml
from pathlib import Path
from collections import Counter
from utils import load_traces, make_llm
from vllm import SamplingParams


config = toml.load("config.toml")

JUDGE_SYSTEM_PROMPT = (
    "# Identity\n"
    "You are a strict mathematical reasoning verifier. You will be given a math "
    "problem, whether the final answer was correct, a prefix of previous "
    "solution steps, and the CURRENT STEP to evaluate.\n\n"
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

def parse_args():
    judges = config["judges"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge",          required = True,    choices = judges.keys())
    parser.add_argument("--output-dir",     type = Path,        default = Path("outputs"))
    parser.add_argument("--n-votes",        type = int,         default = 3)
    parser.add_argument("--max-model-len",  type = int,         default = 12288)
    parser.add_argument("--max-tokens",     type = int,         default = 8192)
    args = parser.parse_args()
    args.judge_model = Path(config["judges"][args.judge])
    if not args.judge_model.exists(): parser.error(f"Judge checkpoint does not exist: {args.judge_model}")
    return args

def parse_verdict(texts: list[str]) -> int | float | None:
    votes = []
    for text in texts:
        matches = VERDICT_RE.findall(text)
        if matches: votes.append(1 if matches[-1].upper() == "CORRECT" else 0)
    if not votes: return None
    total, half = sum(votes), len(votes) / 2
    return 1 if total > half else 0 if total < half else 0.5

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

def judge_traces(llm, traces, sampling_params, args):
    all_prompts, index_map = [], [] # (trace_idx, seg_idx)
    for trace_idx, trace in enumerate(traces):
        segments = trace.get("segments", [])
        prev_texts = []
        for seg_idx, (seg_text, _, _) in enumerate(segments):
            all_prompts.append(
                build_judge_messages(
                    question        = trace["question"],
                    ground_truth    = trace["ground_truth"],
                    prev_steps      = prev_texts,
                    current_step    = seg_text,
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
        seg_text, _, _ = traces[trace_idx]["segments"][seg_idx]
        raw_responses = [x.text.strip() for x in request_output.outputs]
        score = parse_verdict(raw_responses)
        judgments_per_trace[trace_idx].append({
            "step_idx": seg_idx,
            "segment": seg_text,
            "score": score,
        })
    results = []
    for trace, step_judgments in zip(traces, judgments_per_trace):
        error_positions = [j["step_idx"] for j in step_judgments if j["score"] == 0]
        if not error_positions:
            first_error = -1
        else:
            first_error = min(error_positions)
        out = trace.copy()
        out["judge_model"] = args.judge
        out["error_positions"] = error_positions
        out["judged_label"] = first_error
        results.append(out)
    return results

def compute_f1(judged):
    err = [t for t in judged if t["label"] != -1]
    corr = [t for t in judged if t["label"] == -1]
    acc_err = sum(t["judged_label"] == t["label"] for t in err) / len(err) if err else 0.0
    acc_corr = sum(t["judged_label"] == -1 for t in corr) / len(corr) if corr else 0.0
    f1 = 2 * acc_err * acc_corr / (acc_err + acc_corr) if (acc_err + acc_corr) else 0.0
    return f1, acc_err, acc_corr

def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_file = args.output_dir / f"ProcessBench_results_{args.judge}.jsonl"
    if output_file.exists():
        judged = load_traces(output_file)
    else:
        traces = load_traces(Path(config["evals"]["process_bench"]["output_path"]))
        llm = make_llm(
            model                   = args.judge_model,
            max_model_len           = args.max_model_len,
            tp_size                 = 4,
            enable_prefix_caching   = True,
        )
        sampling_params = SamplingParams(
            n                   = args.n_votes,
            temperature         = 0.6,
            top_p               = 0.95,
            max_tokens          = args.max_tokens,
            skip_special_tokens = True,
        )
        judged = judge_traces(llm, traces, sampling_params, args)

        with output_file.open("w", encoding="utf-8") as file:
            for item in judged:
                file.write(json.dumps(item, ensure_ascii=False) + "\n")

    f1, acc_err, acc_corr = compute_f1(judged)
    print(f"[{args.judge}] F1: {f1:.4f} | ErrAcc: {acc_err:.4f} | CorrAcc: {acc_corr:.4f}")

if __name__ == "__main__":
    main()
