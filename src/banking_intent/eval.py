# src/banking_intent/eval.py
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from banking_intent.data import read_jsonl, write_jsonl
from banking_intent.labels import canonicalize
from banking_intent.prompt import make_prompt


def run_eval(adapter: Path, name: str, batch: int = 32) -> None:
    info = json.loads((adapter / "train_info.json").read_text())
    labels = json.loads(Path("data/labels.json").read_text())
    label_set = set(labels)
    test = read_jsonl(Path("data/test_400.jsonl"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(adapter)
    tok.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(info["base_model"])
    model = model.to(device=device, dtype=dtype)  # pyright: ignore[reportCallIssue]

    model = PeftModel.from_pretrained(model, adapter).eval()

    preds = []
    correct = invalid = prompt_tokens = 0

    for i in range(0, len(test), batch):
        chunk = test[i : i + batch]
        enc = tok(
            [make_prompt(e["text"]) for e in chunk],
            return_tensors="pt",
            padding=True,
            add_special_tokens=False,
        ).to(device)
        prompt_tokens += int(enc["attention_mask"].sum())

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

        for e, t in zip(chunk, texts):
            pred = canonicalize(t, labels)
            if pred not in label_set:
                invalid += 1
            if pred == e["label"]:
                correct += 1
            preds.append(
                {"id": e["id"], "text": e["text"], "gold": e["label"], "pred": pred}
            )
    n = len(test)
    result = {
        "name": name,
        "frac": info["frac"],
        "n_train": info["n_train"],
        "n": n,
        "accuracy": correct / n,
        "invalid_rate": invalid / n,
        "avg_prompt_tokens": prompt_tokens / n,
        "device": device,
    }

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    (results_dir / f"lora_{name}.json").write_text(json.dumps(result, indent=2))
    write_jsonl(results_dir / f"lora_{name}_predictions.jsonl", preds)
    print(result)
