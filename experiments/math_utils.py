#!/usr/bin/env python3
"""
Utility script for mathematics: includes loading datasets, parsing math answers,
definitions of closeness, etc.
"""
import toml
from pathlib import Path
import numpy as np
from dataclasses import dataclass, field
from latex2sympy2_extended import NormalizationConfig
from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse
from datasets import load_dataset


config = toml.load("config.toml")

MATH_EXTRACTION_CONFIG = [
    LatexExtractionConfig(
        normalization_config=NormalizationConfig(nits=False, malformed_operators=False, basic_latex=True, boxed="all", units=True,),
        boxed_match_priority=0,
        try_extract_without_anchor=False,
    ),
    ExprExtractionConfig(),
]

class Close:
    def __init__(self, dataset = "aime25"):
        self.dataset = dataset
        aime_thresholds = {"equal": 1e-5, "near": lambda t: max(2.0, min(abs(t) * 0.05, 9.0))}
        math_thresholds = {"equal": 1e-9, "near": lambda t: 1.0 if np.isclose(0.0, t, atol=1e-9) else (abs(t) * 0.05)}
        self.thresholds = {
            "aime25":  aime_thresholds,
            "aime26":  aime_thresholds,
            "aime2526":  aime_thresholds,
            "math500": math_thresholds,
        }

    def equal(self, prediction, target):
        tolerance = self.thresholds[self.dataset]["equal"]
        return np.isclose(prediction, target, atol=tolerance)

    def categorize(self, predictions, target):
        tolerance = self.thresholds[self.dataset]["near"]
        if not predictions: return "MISSED"
        if any(np.isclose(prediction, target, atol=tolerance(target)) for prediction in predictions):
            return "NEAR"
        return "FAR"

class MathProcessor:
    def __init__(self, dataset = "aime25"):
        eval_datasets  = config["evals"]["datasets"]
        if dataset not in eval_datasets: raise ValueError("Dataset not supported.")
        self.equality = Close(dataset)

    def verify(self, ground_truth, response):
        """ Verify whether at least one extracted answer matches the ground truth. """
        target = self._process_ground_truth(ground_truth)
        if target is None: raise ValueError("The ground truth does not exist.")
        predictions = self.parse_answers(response)
        return any(self.equality.equal(prediction, target) for prediction in predictions)

    def parse_answers(self, response):
        """ Extract numeric candidates from a model response using math_verify. """
        values = []
        predictions = self._extractor(response)
        if not predictions: return []
        for prediction in predictions:
            try:
                if hasattr(prediction, "evalf"):
                    value = float(prediction.evalf())
                else:
                    value = float(prediction)
                if np.isfinite(value):
                    values.append(value)
            except (TypeError, ValueError, AttributeError, OverflowError):
                continue
        return list(set(values))
    
    def label(self, ground_truth, response):
        target = self._process_ground_truth(ground_truth)
        if target is None: raise ValueError("The ground truth does not exist.")
        predictions = self.parse_answers(response)
        return self.equality.categorize(predictions, target)

    def _process_ground_truth(self, ground_truth):
        assert isinstance(ground_truth, str)
        if "\\boxed" not in ground_truth:
            ground_truth = f"\\boxed{{{ground_truth}}}"
        gts = self._extractor(ground_truth)
        if not gts: return None
        gts = [i for i in gts if hasattr(i, "evalf")]
        pgts = []
        for gt in gts:
            try:
                res = float(gt.evalf())
                pgts.append(res)
            except (TypeError, ValueError, AttributeError, OverflowError):
                continue
        gts = list(set(pgts))
        if not gts: return None
        return gts[0]

    @staticmethod
    def _extractor(response):
        if not isinstance(response, str):
            raise ValueError(f"The input for parsing must be a string, and not {type(response)}.")
        try:
            parsed = parse(
                response,
                extraction_config=MATH_EXTRACTION_CONFIG,
                extraction_mode="first_match",
            )
        except Exception:
            return None
        return parsed

@dataclass(frozen=True)
class DatasetSpec:
    path: Path | None = None
    include: tuple[str, ...] = ()
    min_abs: float | None = None
    max_abs: float | None = None
    @classmethod
    def from_config(cls, name: str, registry: dict) -> "DatasetSpec":
        if name not in registry:
            raise KeyError(f"Unknown dataset '{name}'. Available: {sorted(registry)}")
        raw = registry[name]
        return cls(
            path=Path(raw["path"]) if "path" in raw else None,
            include=tuple(raw.get("include", ())),
            min_abs=raw.get("min_abs"),
            max_abs=raw.get("max_abs"),
        )
    def in_bounds(self, value: float) -> bool:
        mag = float(np.abs(value))
        if self.min_abs is not None and not (mag > self.min_abs):
            return False
        if self.max_abs is not None and not (mag < self.max_abs):
            return False
        return True

def _load_atomic(spec: DatasetSpec, split: str, math_processor) -> tuple[list[str], list[str]]:
    if not spec.path.exists():
        raise FileNotFoundError(f"Dataset does not exist: {spec.path}")
    dataset = load_dataset(str(spec.path), split=split)
    questions, ground_truths = [], []
    for item in dataset:
        raw_answer = str(item["answer"])
        gt = math_processor._process_ground_truth(raw_answer)
        if gt is None or not spec.in_bounds(gt):
            continue
        qkey = "problem" if "problem" in item else "question"
        questions.append(str(item[qkey]))
        ground_truths.append(raw_answer)
    return questions, ground_truths

def load_questions_and_answers(dataset_name, split, math_processor = None, _seen = frozenset()):
    if dataset_name in _seen:
        raise ValueError(f"Cyclic dataset include detected: {dataset_name}")
    registry = config["evals"]["datasets"]
    spec = DatasetSpec.from_config(dataset_name, registry)
    if math_processor is None:
        math_processor = MathProcessor(dataset_name)
    if spec.include:
        questions, ground_truths = [], []
        for child in spec.include:
            q, gt = load_questions_and_answers(
                child, split=split, math_processor=math_processor, _seen=_seen | {dataset_name}
            )
            questions.extend(q)
            ground_truths.extend(gt)
        return questions, ground_truths
    if spec.path is None:
        raise ValueError(f"Dataset '{dataset_name}' must define either 'path' or 'include'.")
    return _load_atomic(spec, split=split, math_processor=math_processor)

