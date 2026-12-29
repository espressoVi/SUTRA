#!/usr/bin/env python3
"""
Stalling quantification on SamplesToEvaluate_{MODE}_*.jsonl.
Computes:
  - Has \\boxed (%)
  - Valid Ans (%)   [valid integer on AIME; valid parsed numeric answer on MATH500]
  - 4-gram Rep (%)
  - Max-Prev F1

Usage:
    python quantify_stalling.py --dataset aime2526
    python quantify_stalling.py --dataset math500
"""
import argparse, json, re, toml
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from math_utils import MathProcessor

DEFAULT_CHECKPOINTS = ["distil", "base", "prefix", "suffix"]
LABELS = {
    "distil": "Distilled",
    "base":   "RLVR (Exact)",
    "close":  "RLVR (Close)",
    "far":    "RLVR (Far)",
    "prefix": "Prefix Masked",
    "suffix": "Suffix Masked",
}

WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "is", "are", "be", "that",
    "this", "we", "it", "and", "or", "by", "as", "on", "at", "from", "with",
    "step",
}

METRICS = [
    ("has_boxed",   "Has \\boxed (%)", 100.0),
    ("valid_ans",   "Valid Ans (%)",   100.0),
    ("rep_4gram",   "4-gram Rep (%)",  100.0),
    ("max_prev_f1", "Max-Prev F1",       1.0),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",        type=str,  default="NATURAL", choices=["NATURAL", "STRAT"])
    parser.add_argument("--dataset",     type=str,  default="math500")
    parser.add_argument("--checkpoints", nargs="+", default=DEFAULT_CHECKPOINTS)
    parser.add_argument("--output-dir",  type=Path, default=Path("outputs"))
    parser.add_argument("--config",      type=Path, default=Path("config.toml"))
    parser.add_argument("--n-boot",      type=int,  default=10000)
    parser.add_argument("--seed",        type=int,  default=42)
    return parser.parse_args()


def extract_segments(trace: dict) -> list[str]:
    """Extract non-terminal step texts from trace['segments'] ([[text, start, end], ...])."""
    segs = [s[0] if isinstance(s, (list, tuple)) else str(s) for s in trace.get("segments", [])]
    return segs[:-1] if len(segs) > 1 else segs


def tokenize(text: str, drop_stop: bool = True) -> list[str]:
    toks = [t.lower() for t in WORD_RE.findall(text)]
    return [t for t in toks if t not in STOPWORDS] if drop_stop else toks


def token_f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    overlap = sum((Counter(a) & Counter(b)).values())
    return (2.0 * overlap / (len(a) + len(b))) if overlap else 0.0


def ngram_rep_rate(text: str, n: int = 4) -> float:
    toks = tokenize(text, drop_stop=False)
    if len(toks) < n:
        return 0.0
    ngrams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - (len(set(ngrams)) / len(ngrams))


def compute_trace_metrics(trace: dict, math_proc: MathProcessor, require_int: bool) -> dict[str, float]:
    response = trace.get("response", "")
    has_boxed = r"\boxed" in response
    answers = math_proc.parse_answers(response)
    valid_ans = any(v.is_integer() for v in answers) if require_int else bool(answers)

    segs = extract_segments(trace)
    content_toks = [tokenize(s, drop_stop=True) for s in segs]
    max_prev_f1s = [
        max(token_f1(content_toks[i], content_toks[j]) for j in range(i))
        for i in range(1, len(content_toks))
    ]

    return {
        "has_boxed":   1.0 if has_boxed else 0.0,
        "valid_ans":   1.0 if valid_ans else 0.0,
        "rep_4gram":   ngram_rep_rate(response, n=4),
        "max_prev_f1": float(np.mean(max_prev_f1s)) if max_prev_f1s else 0.0,
    }


def load_by_question(
    path: Path, math_proc: MathProcessor, require_int: bool
) -> tuple[int, dict[str, dict[str, float]]]:
    raw = {m: defaultdict(list) for m, _, _ in METRICS}
    n_traces = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            trace = json.loads(line)
            vals = compute_trace_metrics(trace, math_proc, require_int)
            q = trace["question"]
            for m, _, _ in METRICS:
                raw[m][q].append(vals[m])
            n_traces += 1

    q_means = {
        m: {q: float(np.mean(vs)) for q, vs in qmap.items()}
        for m, qmap in raw.items()
    }
    return n_traces, q_means


def paired_boot(
    target_q: dict[str, float],
    ref_q: dict[str, float],
    scale: float,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    common = sorted(set(target_q) & set(ref_q))
    diffs = np.array([target_q[q] - ref_q[q] for q in common], dtype=float) * scale
    obs = float(np.mean(diffs))
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boot = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_two = float((1 + np.sum(np.abs(boot - obs) >= abs(obs))) / (n_boot + 1))
    return obs, float(lo), float(hi), p_two


def fmt_p(p: float) -> str:
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def main():
    args = parse_args()
    variants = toml.load(args.config)["LLM"]["qwen3_8B"]["variants"]
    math_proc = MathProcessor(args.dataset)
    require_int = args.dataset.lower().startswith("aime")
    rng = np.random.default_rng(args.seed)

    results, counts = {}, {}
    for ckpt in args.checkpoints:
        ckpt_name = Path(variants[ckpt]).name
        path = args.output_dir / f"SamplesToEvaluate_{args.mode}_{ckpt_name}_{args.dataset}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")
        counts[ckpt], results[ckpt] = load_by_question(path, math_proc, require_int)

    print(f"Stalling Quantification [{args.dataset} | {args.mode}]")
    col_w = 14
    header = f"{'Metric':<18} " + " ".join(f"{LABELS.get(c, c):>{col_w}}" for c in args.checkpoints)
    print("\n" + header)
    print("-" * len(header))
    print(f"{'# Traces':<18} " + " ".join(f"{counts[c]:>{col_w}d}" for c in args.checkpoints))
    print("-" * len(header))

    for key, name, scale in METRICS:
        row = [f"{float(np.mean(list(results[c][key].values()))) * scale:>{col_w}.2f}" for c in args.checkpoints]
        print(f"{name:<18} " + " ".join(row))

    if "base" in results:
        for comp in ("prefix", "suffix"):
            if comp not in results:
                continue
            print(f"\n=== Paired Bootstrap: {LABELS[comp]} - {LABELS['base']} (Question-Level, B={args.n_boot}) ===")
            hdr = f"{'Metric':<18} {'Δ':>9} {'95% CI':>21} {'p(2-sid)':>10}"
            print(hdr)
            print("-" * len(hdr))
            for key, name, scale in METRICS:
                d, lo, hi, p = paired_boot(results[comp][key], results["base"][key], scale, args.n_boot, rng)
                print(f"{name:<18} {d:>+9.2f} {f'[{lo:+.2f}, {hi:+.2f}]':>21} {fmt_p(p):>10}")

if __name__ == "__main__":
    main()
