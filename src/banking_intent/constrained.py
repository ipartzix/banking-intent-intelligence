#src/banking_intent/constrained.py

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from banking_intent.prompt import make_prompt

BASE = "Qwen/Qwen3-0.6B"


class ConstrainedClassifier:
    def __init__(self, adapter_dir, labels):
        self.labels = labels
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(adapter_dir)
        model = AutoModelForCausalLM.from_pretrained(BASE).to(dtype)
        model = PeftModel.from_pretrained(model, adapter_dir)
        self.model = model.merge_and_unload().to(self.device).eval()
        # same answer format as training: " label<eos>"
        self.answers = [
            self.tok(" " + l + self.tok.eos_token, add_special_tokens=False)["input_ids"]
            for l in labels
        ]

    @torch.no_grad()
    def scores(self, text):
        prompt_ids = self.tok(make_prompt(text), add_special_tokens=False)["input_ids"]
        P = len(prompt_ids)
        seqs = [prompt_ids + a for a in self.answers]
        L = max(len(s) for s in seqs)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s)
            mask[i, : len(s)] = 1
        hidden = self.model.model(
            input_ids=ids.to(self.device), attention_mask=mask.to(self.device)
        ).last_hidden_state
        out = []
        for i, a in enumerate(self.answers):
            h = hidden[i, P - 1 : P - 1 + len(a)]   # states that predict the answer tokens
            logp = F.log_softmax(self.model.lm_head(h).float(), dim=-1)
            out.append(logp[torch.arange(len(a)), torch.tensor(a)].sum())
        return torch.stack(out)                      # one score per label

    def predict(self, text):
        s = self.scores(text)
        probs = torch.softmax(s, dim=0)
        k = int(probs.argmax())
        return self.labels[k], float(probs[k])

    def predict_full(self, text):
        s = self.scores(text)
        probs = torch.softmax(s, dim=0)
        top2 = torch.topk(probs, 2)
        k = int(top2.indices[0])
        return {
            "pred": self.labels[k],
            "prob": float(top2.values[0]),
            "margin": float(top2.values[0] - top2.values[1]),
            "raw_logp": float(s[k]),     # absolute score, not normalized over labels
        }
