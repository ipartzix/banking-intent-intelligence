# scripts/verify_merged.py
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from banking_intent.data import read_jsonl
from banking_intent.labels import canonicalize
from banking_intent.prompt import make_prompt

MERGED = sys.argv[1] if len(sys.argv) > 1 else "outputs/merged"
N = 50


def main() -> None:
    labels = json.loads(Path("data/labels.json").read_text())
    test = read_jsonl(Path("data/test_400.jsonl"))[:N]
    old = {
        r["id"]: r["pred"]
        for r in read_jsonl(Path("results/lora_100_predictions.jsonl"))
    }

    tok = AutoTokenizer.from_pretrained(MERGED)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MERGED).float().eval()

    enc = tok(
        [make_prompt(e["text"]) for e in test],
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    with torch.no_grad():
        out = model.generate(  # pyright: ignore[reportAttributeAccessIssue]
            **enc,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    texts = tok.batch_decode(
        out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True
    )
    preds = [canonicalize(t, labels) for t in texts]

    same = sum(p == old[e["id"]] for p, e in zip(preds, test))
    correct = sum(p == e["label"] for p, e in zip(preds, test))
    print(f"identical to original LoRA predictions: {same}/{N}")
    print(f"accuracy on these {N}: {correct}/{N}")


if __name__ == "__main__":
    main()
