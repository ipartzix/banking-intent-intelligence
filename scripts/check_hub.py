import sys

import torch
from huggingface_hub import HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer

from banking_intent.prompt import make_prompt

repo = sys.argv[1]
info = HfApi().model_info(repo)
print(repo, "| last modified:", info.last_modified)
print("files:", [s.rfilename for s in info.siblings])

tok = AutoTokenizer.from_pretrained(repo)
m = AutoModelForCausalLM.from_pretrained(repo).eval()
for t in ["what's the capital of japan", "my card has not arrived yet"]:
    enc = tok(make_prompt(t), return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = m.generate(
            **enc, max_new_tokens=24, do_sample=False,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
        )
    print(" ", t, "->", tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip())