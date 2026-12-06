# src/banking_intent/push_to_hub.py
import argparse
from pathlib import Path

from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from banking_intent.prompt import make_prompt

BASE = "Qwen/Qwen3-0.6B"
MERGED_DIR = Path("outputs/merged")
GITHUB = "https://github.com/ipartzix/banking-intent-intelligence"


def build_card() -> str:
    prompt = make_prompt("<your message>")
    prompt_block = "\n".join("    " + line for line in prompt.splitlines())
    header = "\n".join(
        [
            "---",
            "license: apache-2.0",
            "base_model: Qwen/Qwen3-0.6B",
            "datasets:",
            "- PolyAI/banking77",
            "tags:",
            "- intent-classification",
            "- banking77",
            "- merged-lora",
            "pipeline_tag: text-generation",
            "library_name: transformers",
            "---",
        ]
    )
    body = f"""# Qwen3-0.6B fine-tuned for Banking77 intent classification

LoRA fine-tune of Qwen/Qwen3-0.6B on PolyAI/banking77 (CC BY 4.0),
merged into the base weights.

## Prompt format (must match exactly)

{prompt_block}

The model answers with one intent name and then stops.

## Results

91.25% accuracy on 400 held-out Banking77 test messages, vs 77.75% for
Gemini 3.5 Flash-Lite (77 labels in its prompt) on the same messages.
One training seed, 400 messages, so treat differences of a point or two
as noise.

## Label quirks

Two Banking77 labels are unusual: `Refund_not_showing_up` (capital R) and
`reverted_card_payment?` (trailing question mark). Map outputs to the
label list before comparing.

## Links and licenses

Code and results: {GITHUB}
Dataset: Banking77, CC BY 4.0. Base model: Qwen3-0.6B, Apache 2.0.
"""
    return header + "\n" + body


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

    api = HfApi()  # reads HF_TOKEN from the environment
    api.create_repo(args.repo, exist_ok=True)
    api.upload_folder(folder_path=str(MERGED_DIR), repo_id=args.repo)
    api.upload_file(
        path_or_fileobj=build_card().encode(),
        path_in_repo="README.md",
        repo_id=args.repo,
    )
    print("pushed to https://huggingface.co/" + args.repo)


if __name__ == "__main__":
    main()
