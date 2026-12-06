# src/banking_intent/push_to_hub.py
import argparse
from pathlib import Path

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-0.6B"
MERGED_DIR = Path("outputs/merged")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, default=Path("outputs/lora_100"))
    p.add_argument("--repo", required=True)  # e.g. ipartzix/qwen3-0.6b-banking77
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.adapter))
    model = AutoModelForCausalLM.from_pretrained(BASE).float()
    model = PeftModel.from_pretrained(model, str(args.adapter))
    model = model.merge_and_unload().half()

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MERGED_DIR))
    tok.save_pretrained(str(MERGED_DIR))
    print("saved merged model to", MERGED_DIR)


if __name__ == "__main__":
    main()
