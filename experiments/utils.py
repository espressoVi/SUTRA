#!/usr/bin/env python3
"""
General utility script: includes loading traces, creating vLLM instances,
computing statistics, etc.
"""
import json, toml 
from pathlib import Path
import numpy as np
from vllm import LLM, SamplingParams

config = toml.load("config.toml")

def make_llm(model, max_model_len, *, tp_size = 4, enable_prefix_caching = False):
    return LLM(
        model                   = str(model),
        max_model_len           = max_model_len,
        tensor_parallel_size    = tp_size,
        pipeline_parallel_size  = 1,
        language_model_only     = True,
        enable_prefix_caching   = enable_prefix_caching,
        #enforce_eager           = True,
        #gpu_memory_utilization  = 0.7,
    )

def load_traces(input_file):
    traces = []
    with input_file.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()
            if not line: continue
            try: traces.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {input_file}, line {line_number}") from error
    return traces

def bootstrap(values, n_iterations = 10_000, alpha = 0.05):
    """ Bootstrap confidence intervals. """
    values = np.asarray(values, dtype=float)
    n_samples = len(values)
    if n_samples == 0: return {"mean": 0.0, "ci_lower": 0.0, "ci_upper": 0.0}
    mean_ent = np.mean(values)
    bootstrap_indices = np.random.choice(np.arange(n_samples), size=(n_iterations, n_samples), replace=True)
    bootstrap_means = np.mean(values[bootstrap_indices], axis=1)
    ci_lower = np.percentile(bootstrap_means, (alpha / 2) * 100)
    ci_upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)
    return {"mean": float(mean_ent), "ci_lower": float(ci_lower), "ci_upper": float(ci_upper)}
