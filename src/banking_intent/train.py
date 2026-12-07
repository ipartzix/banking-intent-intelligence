# src/banking_intent/train.py

import json
import logging
import math
from pathlib import Path
import pandas as pd

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

from banking_intent.data import OOS_LABEL, ensure_data, get_labels, load_oos_lines, load_split
from banking_intent.encode import tokenize_example

logger = logging.getLogger(__name__)

BASE = "Qwen/Qwen3-0.6B"
VAL_SIZE = 500
BATCH_SIZE = 16
WARMUP_RATIO = 0.03


def run_train(
    frac: float = 1.0,
    epochs: float = 3,
    lr: float = 2e-4,
    out: Path = Path("outputs/lora_100"),
    seed: int = 42,
    oos_path: Path | None = None,
) -> None:
    
    paths = ensure_data()
    df = load_split(paths["train"])
    get_labels(df)  # validates there are 77 labels

    if oos_path is not None:
        oos_df = pd.DataFrame(
            {"text": load_oos_lines(oos_path), "category": OOS_LABEL}
        )
        df = pd.concat([df, oos_df], ignore_index=True)
        logger.info("added %d out_of_scope rows", len(oos_df))

    # Split indices (not frames) so pyright keeps df types clean
    tr_idx, val_idx = train_test_split(
        np.arange(len(df)),
        test_size=VAL_SIZE,
        stratify=df["category"],
        random_state=seed,
    )
    train_df = df.iloc[tr_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    if frac < 1.0:
        keep_idx, _ = train_test_split(
            np.arange(len(train_df)),
            train_size=frac,
            stratify=train_df["category"],
            random_state=seed,
        )
        train_df = train_df.iloc[keep_idx].reset_index(drop=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    train_enc = [
        tokenize_example(tok, t, c)
        for t, c in zip(train_df["text"], train_df["category"])
    ]
    val_enc = [
        tokenize_example(tok, t, c) for t, c in zip(val_df["text"], val_df["category"])
    ]
    logger.info("train=%d val=%d", len(train_enc), len(val_enc))

    # Mask sanity check: only the label + EOS tokens may be scored
    ex = train_enc[0]
    gold = train_df.iloc[0]["category"]
    scored = [t for t in ex["labels"] if t != -100]
    decoded = tok.decode(scored)
    expected = " " + gold + tok.eos_token
    assert decoded == expected, f"mask check failed : {decoded!r} != {expected!r}"

    # float32 weights + fp16 autocast: the T4 has no bf16 support
    model = AutoModelForCausalLM.from_pretrained(BASE).float()

    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # Explicit integer warmup so behavior doesn't depend on transformers version
    steps_per_epoch = math.ceil(len(train_enc) / BATCH_SIZE)
    warmup = int(WARMUP_RATIO * steps_per_epoch * epochs)
    logger.info("steps/epoch=%d warmup_steps=%d", steps_per_epoch, warmup)

    args = TrainingArguments(
        output_dir=str(out),
        num_train_epochs=epochs,
        remove_unused_columns=False,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup,
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="no",
        fp16=torch.cuda.is_available(),
        report_to="none",
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_enc,
        eval_dataset=val_enc,
        data_collator=DataCollatorForSeq2Seq(
            tok, padding=True, label_pad_token_id=-100
        ),
    )
    trainer.train()

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))

    final_eval_loss = None
    for entry in reversed(trainer.state.log_history):
        if "eval_loss" in entry:
            final_eval_loss = entry["eval_loss"]
            break

    info = {
        "frac": frac,
        "n_train": len(train_enc),
        "epochs": epochs,
        "lr": lr,
        "seed": seed,
        "base_model": BASE,
        "batch_size": BATCH_SIZE,
        "warmup_steps": warmup,
        "final_eval_loss": final_eval_loss,
    }
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
