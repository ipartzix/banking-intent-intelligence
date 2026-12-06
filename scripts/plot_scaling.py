# scripts/plot_scaling.py

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"


def load_baseline(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        "model": data["model"],
        "accuracy": data["accuracy"],
        "tokens_per_query": data["input_tokens"] / data["n"],
    }


def load_runs(results_dir: Path) -> pd.DataFrame:
    files = sorted(results_dir.glob("lora_*.json"))
    assert len(files) == 4, f"expected 4 result files, found {len(files)}"
    rows = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    cols = ["name", "frac", "n_train", "accuracy", "invalid_rate", "avg_prompt_tokens"]
    df: pd.DataFrame = pd.DataFrame(rows)
    df = pd.DataFrame(rows, columns=cols)
    return df.sort_values(by="n_train").reset_index(drop=True)


def plot(df: pd.DataFrame, baseline: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    acc = df["accuracy"] * 100
    ax.plot(df["n_train"], acc, marker="o", label="Qwen3-0.6B + LoRA")
    for x, y in zip(df["n_train"], acc):
        ax.annotate(
            f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8), ha="center"
        )
    base = baseline["accuracy"] * 100
    ax.axhline(
        base, color="red", linestyle="--", label=f"{baseline['model']} ({base:.2f}%)"
    )
    ax.set_xscale("log")
    ax.set_xticks(df["n_train"])
    ax.set_xticklabels(df["n_train"])
    ax.set_xlabel("Training examples (log scale)")
    ax.set_ylabel("Accuracy on 400 test messages (%)")
    ax.set_title("Banking77: accuracy vs training data")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    baseline = load_baseline(RESULTS / "gemini-3.5-flash-lite_baseline.json")
    df = load_runs(RESULTS)
    df.to_csv(RESULTS / "scaling.csv", index=False)
    plot(df, baseline, RESULTS / "scaling.png")

    print(df.to_string(index=False))
    print(f"\nBaseline: {baseline['model']} {baseline['accuracy']:.2%}")

    wins = df[df["accuracy"] >= baseline["accuracy"]]
    if wins.empty:
        print("No run matches the baseline")
    else:
        n_min = int(wins.iloc[0]["n_train"])
        print(f"Smallest run that matches or beats it: {n_min} examples")

    lora_tokens = df.iloc[-1]["avg_prompt_tokens"]
    print(
        f"Input tokens/query: baseline {baseline['tokens_per_query']:.0f} "
        f"vs LoRA {lora_tokens:.0f}"
    )


if __name__ == "__main__":
    main()
