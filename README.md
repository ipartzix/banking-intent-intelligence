# Banking Intent Intelligence

Parameter-efficient fine-tuning of a small language model (Qwen3-0.6B + LoRA) to classify banking customer messages into 77 intents, with reproducible experiments, evaluation, and deployment.

> **Status: Phase 0 (repository and environment setup).** No results exist yet. Every number in this README will be filled in only after it is measured.

## Problem

Banking customers write in natural language: "my card hasn't arrived", "why was my transfer declined", "I see a charge I don't recognise". Routing these messages to the right category by hand does not scale. This project builds an automated intent classifier and asks a concrete question:

**Can a 0.6B-parameter model, fine-tuned with LoRA on about 10,000 labeled examples, classify 77 banking intents accurately enough to compete with a large general-purpose LLM, while being cheap and able to run on its own hardware?**

I do not assume the answer is yes. Whatever the measurements show will be reported, including if the small model trails.

## Objectives

1. Understand parameter-efficient fine-tuning (LoRA) mathematically and in practice.
2. Build classical ML baselines (TF-IDF + Logistic Regression / Naive Bayes).
3. Evaluate the frozen Qwen3-0.6B as a no-training baseline.
4. Fine-tune Qwen3-0.6B with LoRA and compare ranks (r=8 vs r=16).
5. Compare accuracy, macro-F1, latency and memory across all systems.
6. Optionally compare against a clearly specified hosted LLM on the same test messages.
7. Build a reusable inference pipeline, a FastAPI backend and a Gradio demo.
8. Containerise with Docker and deploy (Hugging Face Spaces, or local as a fallback).
9. Publish reproducible experiments and honest documentation.

## Dataset

- **Banking77** ([PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77)): about 10,000 training and 3,080 test messages, 77 intents, license CC BY 4.0.
- The official test split stays untouched until final evaluation.
- Training data is split 90% train / 10% validation, stratified, with a fixed seed.

## Models and methods

| Component | Choice |
| --- | --- |
| Base model | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (Apache 2.0) |
| Fine-tuning | LoRA via Hugging Face PEFT |
| Classical baselines | TF-IDF + Logistic Regression, TF-IDF + Multinomial Naive Bayes |
| Optional LLM baseline | One hosted LLM with the 77 labels in the prompt, fixed prompt, temperature 0 |
| Training hardware | Kaggle GPU / Google Colab (T4) |
| Serving | FastAPI + Gradio, Docker |

### LoRA in one line

Instead of updating a weight matrix W directly, LoRA freezes W and learns a low-rank update: W' = W + BA, where A and B are small trainable matrices of rank r. Trainable parameters per adapted matrix: r(d_in + d_out).

### Training format

Plain prompt, loss computed only on the answer tokens (prompt tokens masked with -100), end-of-sequence token after the label so generation stops. The label list is not in the prompt; the model must learn the 77 names from data.

## Planned experiments

| ID | System | Accuracy | Macro-F1 |
| --- | --- | --- | --- |
| EXP-001 | TF-IDF + Logistic Regression | TBD | TBD |
| EXP-002 | Frozen Qwen3-0.6B | TBD | TBD |
| EXP-003 | Qwen3-0.6B + LoRA (r=8) | TBD | TBD |
| EXP-004 | Qwen3-0.6B + LoRA (r=16) | TBD | TBD |
| Optional | Hosted LLM baseline (model name, date, prompt documented) | TBD | TBD |

Planned extra: a data-scaling curve (10%, 25%, 50%, 100% of training data) to find how many labeled examples the small model needs to match the baseline.

Also tracked per experiment: seed, model revision, LoRA settings, learning rate, batch size, epochs, hardware, training time, peak memory, inference latency.

## Planned repository layout

```text
banking-intent-intelligence/
  configs/            data / model / training YAML
  data/               dataset notes (no raw data committed)
  notebooks/          exploration, baselines, error analysis
  src/banking_intent/ data, baselines, models, training, evaluation, utils
  deployment/         FastAPI app, Gradio app, Dockerfile
  tests/              pytest suite
  reports/            figures, evaluation, experiment records
  scripts/            train / evaluate / predict entry points
  docs/               architecture, methodology, experiments, deployment
```

Model weights are not committed to git; they will live on the Hugging Face Hub.

## Roadmap

| Phase | Description | Status |
| --- | --- | --- |
| 0 | Repository and environment setup | In progress |
| 1 | Dataset engineering | Not started |
| 2 | Classical ML baselines | Not started |
| 3 | Understanding Qwen3 (frozen baseline) | Not started |
| 4 | LoRA fine-tuning | Not started |
| 5 | Model evaluation and error analysis | Not started |
| 6 | Inference engineering | Not started |
| 7 | FastAPI backend | Not started |
| 8 | Gradio interface | Not started |
| 9 | Docker and deployment | Not started |
| 10 | Documentation and release | Not started |

## Development setup

Machine: Pop!_OS, Python 3.11, [uv](https://docs.astral.sh/uv/) for environments. No local GPU; training runs on Kaggle or Colab.

```bash
git clone git@github.com:ipartzix/banking-intent-intelligence.git
cd banking-intent-intelligence
uv sync
```

Tooling: Ruff (lint/format), Pyright (types), Pytest (tests), GitHub Actions (CI).

## Limitations (so far)

- Nothing has been trained or measured yet.
- Once evaluated, results will come from a single seed unless stated otherwise.
- Any hosted-LLM comparison will reflect one prompt and one model version on one date.
- Predictions from the demo are experimental and are not financial advice or automated banking decisions.

## Licenses and attribution

- Dataset: Banking77, CC BY 4.0 (PolyAI).
- Base model: Qwen3-0.6B, Apache 2.0.
- Project idea adapted from Aarti Sinha's ML Project Lab ("5 ML Projects" guide), extended with classical baselines, a structured package, an API and deployment.
- Project code: MIT (LICENSE to be added).

## Author

Partha Paul ([@ipartzix](https://github.com/ipartzix))
