import json
import sys

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

repo = sys.argv[1]
local_dir = "outputs/lora_100_oos"

hub_w = hf_hub_download(repo, "adapter_model.safetensors")
hub_info = json.load(open(hf_hub_download(repo, "train_info.json")))
loc_info = json.load(open(f"{local_dir}/train_info.json"))
print("local train_info:", loc_info)
print("hub   train_info:", hub_info)

a = load_file(f"{local_dir}/adapter_model.safetensors")
b = load_file(hub_w)
print("same tensor names:", set(a) == set(b), "| count:", len(a), len(b))

worst = 0.0
for k in a:
    if k in b:
        worst = max(worst, (a[k].float() - b[k].float()).abs().max().item())
print("max abs difference across all tensors:", worst)