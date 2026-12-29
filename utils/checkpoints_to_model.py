import os, shutil, re, torch, sys, argparse
from transformers import AutoModelForCausalLM, AutoTokenizer

def main(model_name):
    base_dir = os.path.join("./models", model_name)
    checkpoints = [d for d in os.listdir(base_dir) if re.match(r"checkpoint-\d+", d)]

    for checkpoint in sorted(checkpoints, key=lambda x: int(x.split("-")[1])):
        step = int(checkpoint.split("-")[1])
        checkpoint_path = os.path.join(base_dir, checkpoint)
        output_path = os.path.join(base_dir, f"{model_name}_{step:04d}")

        print(f"Saving {checkpoint_path} -> {output_path}")
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint_path,
            dtype = torch.bfloat16,
            device_map="cpu"
        )
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        model.save_pretrained(output_path, max_shard_size="5GB")
        tokenizer.save_pretrained(output_path)
        print(f"Saved.")

        shutil.rmtree(checkpoint_path)
        print(f"Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog = "python utils/checkpoints_to_model.py",)
    parser.add_argument('model', type = str, default  = "qwen3_8B_rlvr_normal",)
    args = parser.parse_args(sys.argv[1:])
    main(args.model)
