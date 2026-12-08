import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from banking_intent.data import (
    OOS_LABEL,
    ensure_data,
    get_labels,
    load_split,
)
from banking_intent.prompt import make_prompt


BASE = "Qwen/Qwen3-0.6B"
MERGED_DIR = Path("outputs/merged")
GITHUB = "https://github.com/ipartzix/banking-intent-intelligence"


def build_card() -> str:
    prompt = make_prompt("<your message>")
    prompt_block = "\n".join(
        "    " + line for line in prompt.splitlines()
    )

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
merged into the base weights. It predicts one of 78 labels: the 77
Banking77 intents plus `out_of_scope`, trained with 369 hand-written
out-of-scope messages (367 unique) added to the training data.

## Prompt format (must match exactly)

{prompt_block}

The model answers with one label name and then stops. The full label
list is in `labels.json` in this repo.

## Results (400 fixed Banking77 test messages, one training seed)

- In-scope accuracy: 92.5% (370/400), 95% CI 89.5 to 94.7. The previous
  version without the out_of_scope label scored 91.25%, so there is no
  regression, and a gap of a point or two is within noise.
- Wrongly predicted out_of_scope on in-scope messages: 1/400.
- Gemini 3.5 Flash-Lite with the 77 labels in its prompt: 77.75% on the
  same messages.

Out-of-scope recall (correctly predicting out_of_scope):

| Set | n | Recall |
| --- | --- | --- |
| Off-topic messages | 51 | 96.1% |
| Off-topic messages, second set | 55 | 98.2% |
| Banking-sounding but unsupported (hand-written, frozen before scoring) | 32 | 84.4% |

Confident misses exist: a question about tax on fixed-deposit interest
was labeled as a top-up fee intent. These sets are small and written by
the author, so treat the numbers as indicative.

## Label quirks

Two Banking77 labels are unusual: `Refund_not_showing_up` (capital R) and
`reverted_card_payment?` (trailing question mark). Map outputs to the
label list before comparing.

## Links and licenses

Code and results: {GITHUB}
Dataset: Banking77, CC BY 4.0. Base model: Qwen3-0.6B, Apache 2.0.
"""

    # Important: return the completed model card.
    return header + "\n" + body


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge LoRA adapter and upload model to Hugging Face Hub."
    )

    parser.add_argument(
        "--adapter",
        type=Path,
        default=Path("outputs/lora_100_oos"),
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Hugging Face repository ID, e.g. ipartzix/qwen3-0.6b-banking-intent",
    )

    args = parser.parse_args()

    if not os.environ.get("HF_TOKEN"):
        raise EnvironmentError(
            "HF_TOKEN is not set. Export your Hugging Face token first."
        )

    if not args.adapter.exists():
        raise FileNotFoundError(
            f"LoRA adapter directory not found: {args.adapter}"
        )

    # Load tokenizer and base model.
    print("Loading tokenizer...")
    tok = AutoTokenizer.from_pretrained(str(args.adapter))

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(BASE).float()

    # Load and merge LoRA adapter.
    print("Loading LoRA adapter...")
    model = PeftModel.from_pretrained(
        model,
        str(args.adapter),
    )

    print("Merging LoRA weights...")
    model = model.merge_and_unload().half()

    # Prepare merged model directory.
    MERGED_DIR.mkdir(parents=True, exist_ok=True)

    print("Saving merged model...")
    model.save_pretrained(str(MERGED_DIR))
    tok.save_pretrained(str(MERGED_DIR))

    # Save all 78 labels.
    print("Loading labels...")
    labels = get_labels(
        load_split(ensure_data()["train"])
    ) + [OOS_LABEL]

    if len(labels) != 78:
        raise ValueError(
            f"Expected 78 labels, but found {len(labels)}. "
            "Upload cancelled."
        )

    if len(set(labels)) != 78:
        raise ValueError("Duplicate labels detected. Upload cancelled.")

    (MERGED_DIR / "labels.json").write_text(
        json.dumps(labels, indent=2),
        encoding="utf-8",
    )

    print(f"Wrote {len(labels)} labels.")
    print(f"Saved merged model to {MERGED_DIR}")

    # Build and validate model card before uploading.
    card = build_card()

    if not card or not card.startswith("---"):
        raise ValueError("Model card generation failed.")

    print(f"Model card generated: {len(card)} characters.")

    # Upload to Hugging Face Hub.
    api = HfApi()

    print(f"Creating/checking repository: {args.repo}")
    api.create_repo(
        repo_id=args.repo,
        exist_ok=True,
    )

    print("Uploading merged model...")
    api.upload_folder(
        folder_path=str(MERGED_DIR),
        repo_id=args.repo,
    )

    print("Uploading model card...")
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=args.repo,
    )

    print(f"Successfully pushed to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
