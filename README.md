# SUTRA: Sound Upstream Trajectories Reinforce Accuracy

**[Soumadeep Saha](https://espressovi.github.io)** · **Krish Sharma** · **Nicholas Asher**

*ANITI, University of Toulouse*

[![HF Collection](https://img.shields.io/badge/Hugging%20Face-SUTRA%20Collection-ffcc00?logo=huggingface&logoColor=black)](https://huggingface.co/collections/espressovi/sutra)
[![Dataset: BODHI-rlvr](https://img.shields.io/badge/Dataset-BODHI--rlvr-blue?logo=huggingface&logoColor=white)](https://huggingface.co/datasets/espressovi/BODHI-rlvr)
[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](LICENSE)


## Abstract

Reinforcement Learning with Verifiable Rewards (RLVR) improves sampling
efficiency, but how outcome supervision improves mathematical reasoning
remains unclear. We investigate the hypothesis that RLVR works by
reinforcing sound upstream reasoning---the prefix of a trajectory---through
relaxed outcome verification, step-level error localization, and selective
policy-loss masking. We find that: (i) relaxing verification to reward
numerically approximate answers preserves exact-answer accuracy gains; (ii)
errors in incorrect trajectories concentrate late, and RLVR substantially
increases the rate of error-free prefixes and improves local step validity,
even among correct outcome trajectories; and (iii) selectively masking the
policy loss reveals a striking asymmetry: withholding supervision from the
final quarter of a trajectory preserves RLVR's gains, whereas withholding it
from the first quarter impairs learning. Surprisingly, prefix-masked training
still yields highly error-free prefixes by stalling---repeating valid setup
statements without advancing the derivation. Together, these findings show
that outcome-based RLVR relies disproportionately on upstream-token
supervision, and suggest that this supervision reinforces locally valid
steps that advance a derivation.

---

## Models & Datasets

All released checkpoints live in the **[SUTRA Hugging Face collection](https://huggingface.co/collections/espressovi/sutra)**.

| Key (`config.toml`) | Hugging Face Repo | Local Path | Training Setup | Paper Name |
|---|---|---|---|---|
| `distil` | [`espressovi/SUTRA-qwen3-8b-distil`](https://huggingface.co/espressovi/SUTRA-qwen3-8b-distil) | `models/qwen3_8B_distil` | Q-LoRA SFT on `BODHI-distillation` | Distilled |
| `base` | [`espressovi/SUTRA-qwen3-8b-rlvr`](https://huggingface.co/espressovi/SUTRA-qwen3-8b-rlvr) | `models/qwen3_8B_rlvr` | Exact reward (`--mode normal`) | RLVR (Exact) |
| `close` | [`espressovi/SUTRA-qwen3-8b-rlvr-close`](https://huggingface.co/espressovi/SUTRA-qwen3-8b-rlvr-close) | `models/qwen3_8B_rlvr_close` | Relaxed `(2, 9, 0.05)` (`--mode near`) | RLVR (Close) |
| `far` | [`espressovi/SUTRA-qwen3-8b-rlvr-far`](https://huggingface.co/espressovi/SUTRA-qwen3-8b-rlvr-far) | `models/qwen3_8B_rlvr_far` | Relaxed `(5, 99, 0.25)` (`--mode sloppy`) | RLVR (Far) |
| `prefix` | [`espressovi/SUTRA-qwen3-8b-rlvr-prefix`](https://huggingface.co/espressovi/SUTRA-qwen3-8b-rlvr-prefix) | `models/qwen3_8B_rlvr_prefix` | Exact + first 25% masked (`--mode prefix`) | Prefix Masked |
| `suffix` | [`espressovi/SUTRA-qwen3-8b-rlvr-suffix`](https://huggingface.co/espressovi/SUTRA-qwen3-8b-rlvr-suffix) | `models/qwen3_8B_rlvr_suffix` | Exact + last 25% masked (`--mode suffix`) | Suffix Masked |

**Datasets:**
- **RLVR training:** [`espressovi/BODHI-rlvr`](https://huggingface.co/datasets/espressovi/BODHI-rlvr) (formatted from `open-r1/DAPO-Math-17k-Processed`)
- **Distillation:** [`espressovi/BODHI-distillation`](https://huggingface.co/datasets/espressovi/BODHI-distillation)
- **Evaluation:** `math-ai/aime25`, `math-ai/aime26`, `math-ai/math500` (`aime2526` = `aime25 ∪ aime26`)
- **Judge validation:** `Qwen/ProcessBench` (`math` split) — already preprocessed at [`data/process_bench.jsonl`](data/process_bench.jsonl) (1,000 entries)

**Judge models (for step-level error localization):**
- Primary: `google/gemma-4-26B-A4B-it` → `models/gemma4_26B` (`gemma4_26B`)
- Ablation: `Qwen/Qwen3.8-27B` → `models/qwen38_27B` (`qwen38_27B`)

---

## Quickstart

### 1. Install

Requires Python `3.13.7` and CUDA 13.0 (see [`pyproject.toml`](pyproject.toml)).

```bash
uv sync
```

Run every command from the repository root, and run experiment scripts directly (`python experiments/<script>.py`, not `python -m`).

> **GPU count:** [`experiments/utils.py`](experiments/utils.py) defaults to `tp_size = 4` for vLLM. If you're on fewer GPUs, change `tp_size` in `make_llm()`.

### 2. Grab the models and eval sets


```bash
# SUTRA checkpoints
hf download espressovi/SUTRA-qwen3-8b-distil      --local-dir models/qwen3_8B_distil
hf download espressovi/SUTRA-qwen3-8b-rlvr        --local-dir models/qwen3_8B_rlvr
hf download espressovi/SUTRA-qwen3-8b-rlvr-close  --local-dir models/qwen3_8B_rlvr_close
hf download espressovi/SUTRA-qwen3-8b-rlvr-far    --local-dir models/qwen3_8B_rlvr_far
hf download espressovi/SUTRA-qwen3-8b-rlvr-prefix --local-dir models/qwen3_8B_rlvr_prefix
hf download espressovi/SUTRA-qwen3-8b-rlvr-suffix --local-dir models/qwen3_8B_rlvr_suffix

# Eval datasets
hf download math-ai/aime25  --repo-type dataset --local-dir data/aime25
hf download math-ai/aime26  --repo-type dataset --local-dir data/aime26
hf download math-ai/math500 --repo-type dataset --local-dir data/math500

# Optional: judge models (only needed for step-level error localization)
hf download google/gemma-4-26B-A4B-it --local-dir models/gemma4_26B
hf download Qwen/Qwen3.8-27B          --local-dir models/qwen38_27B
```

---

## Reproducing Evaluations & Analysis

Every script writes into `outputs/` and skips files that already exist. Replace `<variant>` with any of `distil | base | close | far | prefix | suffix`.

### 1. Generate rollouts (and print accuracy)

```bash
python experiments/generate_traces.py <variant> \
    --dataset aime25 aime26 aime2526 math500 \
    --generate 32 \
    --max-retries 7 \
    --max-len 4096 \
    --temperature 1.0 \
    --top-p 1.0
```

Prints round-0 accuracy with 95% bootstrap CIs and writes `outputs/MoreTraces_<ckpt>_<dataset>.jsonl`, tagging every trace as `NEAR` (within tolerance, including exact), `FAR`, or `MISSED` (unparseable).

### 2. Sample & segment traces

```bash
python experiments/sample_traces.py <variant> \
    --dataset aime2526 math500 \
    --mode NATURAL \
    --number 3
```

- `NATURAL`: uniform on-policy sample per question (used for error-free prefix rates and stalling metrics).
- `STRAT`: retains questions with at least one `EXACT`, one non-exact `NEAR`, and one `FAR` rollout, sampling `--number // 3` of each.

Steps are segmented by [`experiments/segmenter.py`](experiments/segmenter.py) (preserving LaTeX blocks and code fences) and saved to `outputs/SamplesToEvaluate_<MODE>_<ckpt>_<dataset>.jsonl`.

### 3. Quantify stalling (no judge needed)

```bash
python experiments/quantify_stalling.py --dataset aime2526 --mode NATURAL
python experiments/quantify_stalling.py --dataset math500  --mode NATURAL
```

Reports `Has \boxed (%)`, `Valid Ans (%)`, `4-gram Rep (%)`, and `Max-Prev F1`, plus question-level paired bootstrap tests (`B=10000`) against `base`. Defaults to `distil base prefix suffix`; pass `--checkpoints ...` to compare others.

### 4. Step-level error localization (judge required)

Validate the judge on ProcessBench first (`data/process_bench.jsonl` is already included):

```bash
python experiments/eval_processbench.py --judge gemma4_26B
python experiments/eval_processbench.py --judge qwen38_27B
```

Score the segmented traces (3-sample majority vote, `T=0.6`, `top_p=0.95`, vLLM prefix caching enabled):

```bash
python experiments/llm_judge_run.py <variant> \
    --dataset aime2526 math500 \
    --mode NATURAL \
    --judge gemma4_26B
```

Then compute `P(error-free 25% prefix)` and `P(error-free 50% prefix)` with 95% bootstrap CIs (terminal `\boxed{}` step excluded):

```bash
python experiments/test_error_free_prefix.py --judge gemma4_26B --dataset aime2526 --mode NATURAL
python experiments/test_error_free_prefix.py --judge qwen38_27B --dataset aime2526 --mode NATURAL
```

---

## Training (RLVR)

Using the released weights is recommended unless you want to modify the training loop. Our runs took ~400 H100-hours each across 4 nodes (1 vLLM rollout node + 3 TRL FSDP training nodes); cluster launch scripts aren't included as they are setup specific.

The core training code is all here for reference:

- [`rlvr.py`](rlvr.py) — Dr. GRPO entry point (`loss_type="dr_grpo"`, `ϵ_low=0.2`, `ϵ_high=0.28`, `G=8`, `T=1.0`, `max_len=4096`, `lr=1e-6`, `bf16`, per-device batch `4`, grad accum `3`, `2.1186` epochs).
- [`utils/MaskedGRPO.py`](utils/MaskedGRPO.py) — `GRPOTrainer` subclass that zeros `completion_mask` on the first or last 25% of completion tokens.
- [`utils/rewards.py`](utils/rewards.py) — exact symbolic reward (`±1.0`), clipped relaxed tolerance reward `max(a, min(|y|·γ, b))`, and format reward (`+0.5` for `</think>` + single `\boxed{}`, `0.0` for single `\boxed{}`, `-0.5` otherwise).
- [`accelerate/large_qwen3_8B.yaml`](accelerate/large_qwen3_8B.yaml) — Accelerate FSDP v2 (`bf16`) config.
- [`utils/checkpoints_to_model.py`](utils/checkpoints_to_model.py) — converts Trainer `checkpoint-*` folders into sharded HF directories (deletes the source checkpoint after saving).

| `--mode` | Reward | Token Masking |
|---|---|---|
| `normal` | Exact (`±1.0`) + format (`±0.5`) | None |
| `near` | Relaxed `(a=2, b=9, γ=0.05)` + format | None |
| `sloppy` | Relaxed `(a=5, b=99, γ=0.25)` + format | None |
| `prefix` | Exact + format | First 25% masked |
| `suffix` | Exact + format | Last 25% masked |

To run it on your own setup, download the training dataset first:

```bash
hf download espressovi/BODHI-rlvr --repo-type dataset --local-dir data/rlvr
```

Then set up `accelerate launch` for your hardware:

```bash
# Single node (vLLM colocated)
accelerate launch \
    --config_file accelerate/large_qwen3_8B.yaml \
    --num_processes 4 \
    --num_machines 1 \
    --rdzv_backend static \
    rlvr.py --model qwen3_8B --mode <normal|near|sloppy|prefix|suffix>

# Multi-node (separate vLLM server)
trl vllm-serve --model models/qwen3_8B_distil --tensor_parallel_size 4
# Add --vllm_host <VLLM_HOST> to the accelerate launch command on training nodes
```

---

## Layout

```text
accelerate/large_qwen3_8B.yaml  # FSDP v2 (bf16) config
config.toml                       # Model paths, HF IDs, dataset filters, train hparams
data/process_bench.jsonl          # Preprocessed ProcessBench MATH split (1,000 entries)
experiments/                      # Trace generation, segmentation, judging, prefix & stalling stats
utils/                            # MaskedGRPOTrainer, rewards, checkpoint conversion
rlvr.py                           # Dr. GRPO / Masked GRPO training script
```

---

## License

Copyright © 2026 [Soumadeep Saha](https://espressovi.github.io). Released under the [MIT License](LICENSE).
