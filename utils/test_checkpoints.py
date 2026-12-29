import torch, toml, os, sys, json, gc
import numpy as np
from pathlib import Path
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from datasets import load_dataset
import argparse
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, ExprExtractionConfig

system_prompt = "Solve the following math problem step-by-step. "\
"Each step should include detailed considerations such as analysing questions, "\
"summarizing relevant findings, brainstorming new ideas, verifying the accuracy"\
" of the current steps, etc. The last line of your response should always be of"\
" the form Answer: $\\boxed{x}$ where 'x' is the final answer to the problem."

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
    ),
    ExprExtractionConfig(),
]

def verify(ground_truth, prediction):
    assert isinstance(ground_truth, int)
    assert isinstance(prediction, list)
    if not prediction: return False
    res = set()
    for pred in prediction:
        if isinstance(pred, int): res.add(pred)
        elif isinstance(pred, float): res.add(int(pred))
        else:
            try: res.add(int(pred))
            except Exception: continue
    return ground_truth in res

def model_statistics(values, n_iterations = 10000, alpha = 0.05):
    n_samples = len(values)
    if n_samples == 0: return {}
    mean_ent = np.mean(values)
    bootstrap_indices = np.random.choice(np.arange(n_samples), size=(n_iterations, n_samples), replace=True)
    bootstrap_means = np.mean(values[bootstrap_indices], axis=1)
    ci_lower = np.percentile(bootstrap_means, (alpha / 2) * 100)
    ci_upper = np.percentile(bootstrap_means, (1 - alpha / 2) * 100)
    return {"mean": 100*float(mean_ent), "ci_lower": 100*float(ci_lower), "ci_upper": 100*float(ci_upper)}

def parse_arguments():
    parser = argparse.ArgumentParser(prog = "python utils/test_checkpoints.py",)
    parser.add_argument('checkpoints',      type = str,     nargs = "+")
    parser.add_argument('--max_len',        type = int,     default = 4096)
    parser.add_argument('--pass_k',         type = int,     default = 32)
    parser.add_argument('--temperature',    type = float,   default = 0.6)
    parser.add_argument('--top_p',          type = float,   default = 0.95)
    args = parser.parse_args(sys.argv[1:])
    assert all([os.path.exists(chkpt) for chkpt in args.checkpoints])
    return args

def create_prompts(queries: list[str], tokenizer) -> list[str]:
    """ Returns a list of prompts with chat template applied. """
    res = []
    for query in queries:
        messages = [{"role": "system", "content": system_prompt,}, {"role": "user", "content": query,}]
        prompt = tokenizer.apply_chat_template(messages, tokenize = False, add_generation_prompt = True)
        res.append(prompt)
    return res

def get_checkpoint_score(model, gen_config, prompts, ground_truths):
    outputs         = model.generate(prompts, gen_config)
    average, passk  = [], []
    for output, ground_truth in zip(outputs, ground_truths):
        all_predicts = []
        for opt in output.outputs:
            answer_parsed = parse(
                opt.text,
                extraction_config = math_extraction_config,
                extraction_mode = "first_match"
            )
            is_correct = verify(ground_truth, answer_parsed)
            all_predicts.append(True if is_correct else False)
        passk.append(np.any(all_predicts))
        average.append(np.mean(all_predicts))
    average, passk = np.array(average), np.array(passk)
    average_stats  = model_statistics(average)
    passk_stats    = model_statistics(passk)
    return average_stats, passk_stats

def main():
    dataset        = load_dataset("data/aime")["train"]
    questions      = [ds["problem"] for ds in dataset]
    ground_truths  = [int(ds["answer"]) for ds in dataset]
    args           = parse_arguments()

    for chkpt in args.checkpoints:
        tokenizer  = AutoTokenizer.from_pretrained(chkpt)
        prompts    = create_prompts(questions, tokenizer)
        gen_config = SamplingParams(
            n                       = args.pass_k,
            temperature             = args.temperature,
            top_p                   = args.top_p,
            max_tokens              = args.max_len,
            skip_special_tokens     = False,
        )
        llm = LLM(
            model                           = chkpt,
            tensor_parallel_size            = 4,
            max_model_len                   = int(2*args.max_len),
            pipeline_parallel_size          = 1,
            language_model_only             = True,
        )
        print("================================================================================")
        print(f"=[ Evaluating : {chkpt} ]=")
        print("================================================================================")
        print(f"=[ Temperature: {args.temperature} ]=")
        print(f"=[ Pass@K: {args.pass_k} ]=")
        print(f"=[ Top_p: {args.top_p} ]=")
        print(f"=[ Max Gen: {args.max_len} ]=")
        print("================================================================================")
        ns, ps = get_checkpoint_score(llm, gen_config, prompts, ground_truths)
        print(f"Average: {ns['mean']:.2f} [{ns['ci_lower']:.2f}, {ns['ci_upper']:.2f}]")
        print(f"Pass@K:  {ps['mean']:.2f} [{ps['ci_lower']:.2f}, {ps['ci_upper']:.2f}]")
        print("================================================================================")
        del llm; gc.collect()

if __name__ == "__main__":
    main()
