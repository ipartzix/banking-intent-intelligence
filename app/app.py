import json
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "ipartzix/qwen3-0.6b-banking77"
MAX_NEW_TOKENS = 24
MAX_CHARS = 500

PROMPT = (
    "Classify the banking customer message into one intent.\nMessage: {text}\nIntent:"
)
LABELS = json.loads((Path(__file__).parent / "labels.json").read_text())
CANON = {label.lower(): label for label in LABELS}

tok = AutoTokenizer.from_pretrained(REPO)
model = AutoModelForCausalLM.from_pretrained(REPO).float().eval()


def classify(text: str) -> str:
    text = (text or "").strip()
    if not text:
        return "Please enter a message."
    text = text[:MAX_CHARS]
    enc = tok(PROMPT.format(text=text), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(  # pyright: ignore
            **enc,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    new_tokens = out[0, enc["input_ids"].shape[1] :]
    raw = tok.decode(new_tokens, skip_special_tokens=True).strip()
    label = CANON.get(raw.lower())
    return label if label else f"{raw} (unrecognized label)"


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Customer message"),
    outputs=gr.Textbox(label="Predicted intent"),
    title="...",
    description="...",
    examples=[
        ["My card has not arrived yet"],
        ["I was charged twice for the same purchase"],
        ["How do I top up my account?"],
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
