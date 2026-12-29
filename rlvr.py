import os, toml, re, sys, json, torch, argparse
from datasets import load_from_disk, load_dataset
from trl import GRPOConfig, GRPOTrainer
from utils.rewards import get_reward_functions
from utils.MaskedGRPO import MaskedGRPOTrainer

config = toml.load("config.toml")
settings = {
    "normal": {"rewards": ["math_acc", "math_format"],        "mask": None,     "extras": None},
    "near":   {"rewards": ["math_acc_sloppy", "math_format"], "mask": None,     "extras": (2, 9, 0.05)},
    "sloppy": {"rewards": ["math_acc_sloppy", "math_format"], "mask": None,     "extras": (5, 99, 0.25)},
    "prefix": {"rewards": ["math_acc", "math_format"],        "mask": "prefix", "extras": None},
    "suffix": {"rewards": ["math_acc", "math_format"],        "mask": "suffix", "extras": None},
}


def parse_arguments():
    parser = argparse.ArgumentParser(
                prog = "accelerate launch --config_file=[accelerate/large_qwen3_8B.yaml] --num_processes 4 --num_machines 1 --rdzv_backend static rlvr.py",
                description = "RLVR training LLM on DAPO-math-17k datasets.",
                epilog="SUTRA project. ©2026. Soumadeep Saha",
    )
    parser.add_argument('--model', required = True, type = str, default = "qwen3_8B", help = "The model to train.",)
    parser.add_argument('--mode',  choices = ["normal", "near", "sloppy", "prefix", "suffix"], type = str, default = "suffix",)
    parser.add_argument('--vllm_host', type = str, default = None, help = "vLLM url.")
    args = parser.parse_args(sys.argv[1:])
    if args.model not in config["LLM"]:
        raise ValueError(f"{args.model} is not a valid model, please check config.toml")
    return args

def main():
    args        = parse_arguments()
    model_path  = config["LLM"][args.model]["base_model"]
    save_path   = config['LLM'][args.model]['save_dir'] + f"_{args.mode}"
    dataset     = load_dataset(config["datasets"]["dataset"])["MATH"]

    print("================================================================================")
    print("=[ Starting Training. ]=========================================================")
    print(f"=[ Model: {args.model}, training in {args.mode} mode. ]=")
    print(f"=[ Saving to: {save_path} ]=")
    print("================================================================================")

    is_colocate = args.vllm_host is None
    vllm_mode   = "colocate" if is_colocate else "server"

    training_args = GRPOConfig(
        output_dir                  = save_path,
        num_generations             = config["train"]["group_size"],
        max_completion_length       = config["train"]["max_len"],
        per_device_train_batch_size = config["train"]["per_device_batch"],
        gradient_accumulation_steps = config["train"]["accumulate"],
        loss_type                   = "dr_grpo",
        epsilon                     = 0.2,
        epsilon_high                = 0.28,
        temperature                 = 1.0,
        use_vllm                    = True,
        vllm_mode                   = vllm_mode,
        vllm_server_host            = args.vllm_host.strip() if not is_colocate else None,
        vllm_gpu_memory_utilization = 0.4 if is_colocate else None,
        learning_rate               = config["train"]["lr"],
        num_train_epochs            = config["train"]["epochs"],
        save_strategy               = "steps",
        save_steps                  = 100,
        save_total_limit            = 3,
        bf16                        = True,
        logging_steps               = 5,
    )
    
    if settings[args.mode]["mask"] is None:
        trainer = GRPOTrainer(
            model            = model_path,
            reward_funcs     = get_reward_functions(**settings[args.mode]),
            args             = training_args,
            train_dataset    = dataset,
        )
    else:
        trainer = MaskedGRPOTrainer(
            model            = model_path,
            reward_funcs     = get_reward_functions(**settings[args.mode]),
            args             = training_args,
            train_dataset    = dataset,
            mask_position    = settings[args.mode]["mask"],
        )
    trainer.train()

if __name__ == "__main__":
    main()
