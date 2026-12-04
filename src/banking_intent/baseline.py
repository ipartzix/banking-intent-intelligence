# src/banking_intent/baseline.py

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from tqdm import tqdm

from banking_intent.data import read_jsonl

MODEL = "gemini-3.5-flash-lite"
TEST_PATH = Path("data/test_400.jsonl")
LABELS_PATH = Path("data/labels.json")
PREDS_PATH = Path("results/gemini-3.5-flash-lite_predictions.jsonl")
SUMMARY_PATH = Path("results/gemini-3.5-flash-lite_baseline.json")
SLEEP_S = 1.0


def build_system_instruction(labels: list[str]) -> str:
    return (
        "You classify banking customer messages. Choose exactly one intent "
        "from the list below and reply with only the intent name.\n\n"
        "Intents:\n" + "\n".join(labels)
    )


def normalize(reply: str, labels: list[str]) -> str | None:
    cleaned = reply.strip().strip("`'\" .")
    lookup = {label.lower(): label for label in labels}
    return lookup.get(cleaned.lower())


def load_done(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {row["id"] for row in read_jsonl(path)}


def ask(
    client: genai.Client,
    model: str,
    text: str,
    config: types.GenerateContentConfig,
) -> tuple[str, int, int]:
    for attempt in range(5):
        try:
            response = client.models.generate_content(
                model=model, contents=text, config=config
            )
        except Exception:
            if attempt == 4:
                raise
            time.sleep((attempt + 1) * 5)
            continue
        usage = response.usage_metadata
        in_tok = (usage.prompt_token_count if usage else 0) or 0
        out_tok = (usage.candidates_token_count if usage else 0) or 0
        return response.text or "", in_tok, out_tok
    raise RuntimeError("unreachable")


def run_baseline(limit: int | None = None) -> None:
    load_dotenv()
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    rows = read_jsonl(TEST_PATH)
    config = types.GenerateContentConfig(
        system_instruction=build_system_instruction(labels),
        temperature=0,
        max_output_tokens=64,
        thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
    )

    PREDS_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(PREDS_PATH)
    todo = [r for r in rows if r["id"] not in done]
    if limit is not None:
        todo = todo[:limit]

    with PREDS_PATH.open("a", encoding="utf-8") as f:
        for row in tqdm(todo):
            t0 = time.time()
            reply, in_tok, out_tok = ask(client, MODEL, row["text"], config)
            latency = time.time() - t0
            record = {
                "id": row["id"],
                "text": row["text"],
                "gold": row["label"],
                "raw": reply,
                "pred": normalize(reply, labels),
                "in_tok": in_tok,
                "out_tok": out_tok,
                "latency": latency,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            time.sleep(SLEEP_S)

    preds = read_jsonl(PREDS_PATH)
    if not preds:
        return
    n = len(preds)
    summary = {
        "model": MODEL,
        "n": n,
        "accuracy": sum(p["pred"] == p["gold"] for p in preds) / n,
        "invalid_rate": sum(p["pred"] is None for p in preds) / n,
        "input_tokens": sum(p["in_tok"] for p in preds),
        "output_tokens": sum(p["out_tok"] for p in preds),
        "avg_latency_s": sum(p["latency"] for p in preds) / n,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
