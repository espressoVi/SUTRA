#!/usr/bin/env python3
"""
Compute P(error-free 25% prefix) and P(error-free 50% prefix)
on AIME2526 NATURAL traces with 95% bootstrap CIs.

Usage:
    python test_error_free_prefix.py --judge gemma4_26B
    python test_error_free_prefix.py --judge qwen38_27B
"""
import argparse
import json
from pathlib import Path

import numpy as np
import toml

CHECKPOINTS = [
    ("distil", "Distilled"),
    ("base",   "RLVR (Exact)"),
    ("close",  "RLVR (Close)"),
    ("far",    "RLVR (Far)"),
    ("prefix",    "RLVR (Prefix Masked)"),
    ("suffix",    "RLVR (Suffix Masked)"),
]
CUTOFFS = (0.25, 0.50)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge",      type=str,  default="gemma4_26B")
    parser.add_argument("--dataset",    type=str,  default="aime2526")
    parser.add_argument("--mode",       type=str,  default="NATURAL")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--config",     type=Path, default=Path("config.toml"))
    parser.add_argument("--n-boot",     type=int,  default=10000)
    parser.add_argument("--seed",       type=int,  default=42)
    return parser.parse_args()


def error_positions(trace: dict) -> list[float]:
    segments = trace.get("segments", [])
    n_steps = len(segments)
    total_len = len(trace.get("response", "")) or (segments[-1][2] if segments else 1)
    max_idx = max(1, n_steps - 1)  # exclude terminal \boxed{} segment

    return [
        ((j["start"] + j["end"]) / 2.0) / total_len
        for j in trace.get("judgments", [])
        if j.get("score") == 0 and j["step_idx"] < max_idx
    ]


def boot_prop(flags: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    n = len(flags)
    mean = float(np.mean(flags))
    idx = rng.integers(0, n, size=(n_boot, n))
    means = flags[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return mean, float(lo), float(hi)


def main():
    args = parse_args()
    variants = toml.load(args.config)["LLM"]["qwen3_8B"]["variants"]
    rng = np.random.default_rng(args.seed)

    print(f"Error-Free Prefix Probability [{args.dataset} | {args.mode} | judge={args.judge} | B={args.n_boot}]")
    hdr = f"{'Model':<15} {'N':>5} {'Error-Free 25% [95% CI]':>26} {'Error-Free 50% [95% CI]':>26}"
    print(hdr)
    print("-" * len(hdr))

    for ckpt, label in CHECKPOINTS:
        ckpt_name = Path(variants[ckpt]).name
        path = args.output_dir / f"Judged_{args.mode}_{args.judge}_{ckpt_name}_{args.dataset}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Missing: {path}")

        flags = {c: [] for c in CUTOFFS}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                errs = error_positions(json.loads(line))
                for c in CUTOFFS:
                    flags[c].append(1.0 if all(pos >= c for pos in errs) else 0.0)

        n = len(flags[0.25])
        cells = []
        for c in CUTOFFS:
            m, lo, hi = boot_prop(np.asarray(flags[c], dtype=float), args.n_boot, rng)
            cells.append(f"{100*m:5.2f}% [{100*lo:5.2f}, {100*hi:5.2f}]")

        print(f"{label:<15} {n:>5d} {cells[0]:>26} {cells[1]:>26}")


if __name__ == "__main__":
    main()
