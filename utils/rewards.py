import os, toml, re, sys, json, math
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify

config = toml.load("config.toml")


math_extraction_config = [
    LatexExtractionConfig(
        normalization_config=NormalizationConfig(
            nits=False,
            malformed_operators=False,
            basic_latex=True,
            boxed="all",
            units=True,
        ),
        boxed_match_priority=0,
        try_extract_without_anchor=False,
    )
]

def extract_numeric(value):
    if not value or not isinstance(value, list): return None
    try:
        return float(value[0].evalf())
    except (TypeError, ValueError, AttributeError, OverflowError):
        return None

def math_accuracy_rewards(completions, completion_ids, reward_model, **kwargs):
    """ Sparse binary accuracy rewards. """
    rewards = []
    for completion, cids, reward_data in zip(completions, completion_ids, reward_model):
        gold_answer = reward_data["ground_truth"]
        content = completion[-1]["content"]
        answer_parsed = parse(
            content,
            extraction_config = math_extraction_config,
            extraction_mode = "first_match"
        )
        is_correct = verify(gold_answer, answer_parsed)
        reward = 1.0 if is_correct else -1.0
        rewards.append(float(reward))
    return rewards

def get_sloppy_reward(a, b, gamma):
    def math_accuracy_sloppy_rewards(completions, completion_ids, reward_model, **kwargs):
        """ Sparse binary accuracy rewards with slop. """
        rewards = []
        for completion, cids, reward_data in zip(completions, completion_ids, reward_model):
            gold_answer = reward_data["ground_truth"]
            content = completion[-1]["content"]
            answer_parsed = parse(
                content,
                extraction_config = math_extraction_config,
                fallback_mode     = "no_fallback",
                extraction_mode   = "first_match"
            )
            if verify(gold_answer, answer_parsed):
                rewards.append(1.0); continue
            y_true, y_pred = float(gold_answer), extract_numeric(answer_parsed)
            if y_pred is None:
                rewards.append(-1.0); continue
            tolerance = max(a, min(y_true*gamma, b))
            reward = 1.0 if (abs(y_true - y_pred) <= tolerance) else -1.0
            rewards.append(float(reward))
        return rewards
    return math_accuracy_sloppy_rewards

def math_format_rewards(completions, completion_ids, **kwargs):
    """ Reward for aligning with format of math responses, i.e., Exactly one \\boxed{} should exist."""
    rewards = []
    for completion, cids in zip(completions, completion_ids):
        content = completion[-1]["content"]
        box_count = content.count(r"\boxed{")
        has_close = "</think>" in content
        if has_close and box_count == 1: reward = 0.5
        elif box_count == 1: reward = 0.0
        else: reward = -0.5
        rewards.append(reward)
    return rewards


def get_reward_functions(rewards: list[str], extras = None, **kwargs) -> list[callable]:
    if extras is None:
        sloppy_reward = None
    else:
        sloppy_reward = get_sloppy_reward(*extras)
    REWARD_FUNC_REGISTRY = {
        "math_acc":         math_accuracy_rewards,
        "math_format":      math_format_rewards,
        "math_acc_sloppy":  sloppy_reward,
    }
    return [REWARD_FUNC_REGISTRY[rewd] for rewd in rewards]
