# Banking Intent Intelligence

A 0.6B-parameter model (Qwen3-0.6B + LoRA) that classifies banking customer messages into 77 intents and rejects off-topic messages. It reaches about 92% accuracy on 400 held-out Banking77 messages (v1: 91.25% with free text generation, 92.0% with constrained label scoring), against **77.75%** for a zero-shot Gemini 3.5 Flash-Lite prompt, while using about 21x fewer input tokens per query and running on a laptop CPU.

[![Model on Hugging Face](https://img.shields.io/badge/model-Hugging%20Face-yellow)](https://huggingface.co/ipartzix/qwen3-0.6b-banking-intent)
![Python](https://img.shields.io/badge/python-3.11-blue)
![License](https://img.shields.io/badge/license-MIT-green)

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E?logoColor=black)
![PEFT LoRA](https://img.shields.io/badge/PEFT-LoRA-orange)
![Qwen3](https://img.shields.io/badge/base%20model-Qwen3--0.6B-6f42c1)
![Gradio](https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![Gemini](https://img.shields.io/badge/baseline-Gemini%203.5%20Flash--Lite-4285F4?logo=googlegemini&logoColor=white)
![Kaggle](https://img.shields.io/badge/trained%20on-Kaggle%20T4-20BEFF?logo=kaggle&logoColor=white)
![uv](https://img.shields.io/badge/uv-DE5FE9?logo=uv&logoColor=white)
![pytest](https://img.shields.io/badge/tested%20with-pytest-0A9EDC?logo=pytest&logoColor=white)

![Demo](docs/demo.gif)

[Longer demo](docs/demo_full.gif)

> Predictions are experimental. This project is not financial advice and must not be used for automated banking decisions.

## Question

Can a small model, fine-tuned with LoRA on about 10,000 labeled examples, classify 77 banking intents well enough to compete with a general-purpose hosted LLM, while being cheap and able to run on its own hardware?

Short answer: on this benchmark, yes. The details and the caveats are below.

## Results

All numbers use the same 400 messages (`data/test_400.jsonl`), a fixed sample of the official Banking77 test split. With n=400, the 95% confidence interval on an accuracy near 90% is about plus or minus 3 points.

| System | Accuracy | Input tokens / query | Latency / query | Runs offline |
| --- | --- | --- | --- | --- |
| Gemini 3.5 Flash-Lite, zero-shot (5 Dec 2026) | 77.75% (311/400) | about 571 | 2.40 s (API round trip) | no |
| Qwen3-0.6B + LoRA, v1, free generation | 91.25% (365/400) | 26.7 | not measured | yes |
| Qwen3-0.6B + LoRA, v1, constrained label scoring | 92.0% (368/400) | 26.7 | 1.33 s mean, 1.73 s p95 (CPU, 2 threads) * | yes |
| Qwen3-0.6B + LoRA, v2, constrained label scoring (adds out-of-scope) | 92.5% (370/400), 95% CI [89.5, 94.7] | 26.7 | 1.33 s mean, 1.73 s p95 (CPU, 2 threads) * | yes |

\* Measured once, through the demo's `predict()` (constrained label scoring, v2 model from the Hub) on the first 40 test messages, after one warm-up call, on a 4-core CPU. v1 has the same architecture and prompt, so the same latency is assumed, not separately measured. Both LoRA models use the same fixed prompt, so their input token counts are the same.

Notes on reading this table:

- **Two ways to get a prediction from the LoRA model.** *Free generation* lets the model write a label as text, which can occasionally be an invalid label. *Constrained label scoring* computes the model's score for every valid label and picks the best, so the answer is always a valid label. The demo uses constrained scoring, and v2 was only evaluated this way, so the fair v1-vs-v2 comparison is the constrained row against the constrained row.
- The Gemini baseline is a single zero-shot prompt with all 77 labels in the system prompt, temperature 0, thinking level low, no few-shot examples. Its 571 input tokens are mostly that label list. A better prompt might score higher, so the claim is that LoRA beats *this* baseline, not that it beats Gemini in general. The prompt is in `src/banking_intent/baseline.py`.
- The LoRA model never sees the label list. It learns the label names from training data, which is why its prompt is only about 27 tokens.
- Latency is not a like-for-like comparison: Gemini's includes network time, the LoRA time is local CPU inference.
- v2 vs v1 under the same scoring (92.5% vs 92.0%, 2 messages) is within noise. v2 is not claimed to be more accurate. It is claimed to add out-of-scope rejection without losing in-scope accuracy.

### How much data does the small model need?

LoRA runs on 10%, 25%, 50% and 100% of the training data (Kaggle T4, same settings, one seed). These use free generation, so the invalid-label rate is measured:

| Training examples | Accuracy | Invalid-label rate |
| --- | --- | --- |
| 950 | 75.5% | 6.25% |
| 2,375 | 84.75% | 1.0% |
| 4,751 | 89.5% | 0.5% |
| 9,503 | 91.25% | 0.0% |

![Scaling curve](results/scaling.png)

The LoRA model passes the Gemini baseline somewhere between 950 and 2,375 training examples. The invalid-label rate (the model generating text that is not one of the 77 labels) falls as data grows and reaches zero at full data.

### Out-of-scope handling (v1 to v2)

A banking classifier has to refuse messages it should not answer ("what is the capital of Japan?"). A classifier trained only on the 77 intents always returns one of them.

**v1: a confidence threshold alone.** The reject rule uses the log-probability of the best label. The threshold (tau = -0.450) is the 5th percentile of scores on 500 validation messages, which rejects about 5% of in-scope messages. On the first out-of-scope test set (`oos_test`, 51 messages) this caught only 68.6%, so a threshold alone was not enough.

**v2: an explicit out-of-scope class.** I wrote 369 out-of-scope training examples (`data/oos_train.txt`), merged them with the Banking77 training data, held out a fresh stratified 500-message validation split, and retrained on the remaining 9,872 examples, so the model can answer "out of scope" itself. Three out-of-scope sets were used for evaluation: `oos_test`, `oos_test2`, and `oos_hard`, which has 32 banking-sounding off-topic messages written and frozen before scoring, and checked for leakage and near-duplicates against the training data.

| Out-of-scope set | v1 + threshold | v2, model decides alone | v2 + threshold (tau = -0.44) |
| --- | --- | --- | --- |
| `oos_test` (51) | 68.6% | 96.1% (49/51) | 98.0% (50/51) |
| `oos_test2` (55) | not evaluated | 98.2% (54/55) | 98.2% (54/55) |
| `oos_hard` (32) | not evaluated | 84.4% (27/32), 95% CI [68, 93] | 96.9% (31/32) |
| In-scope false rejects (of 400) | about 5% | 0.25% (1/400) | 5% (20/400) |

v1 was only scored on `oos_test`; the other two sets were written later. In both threshold columns, tau is the 5th percentile of in-domain validation scores, chosen without looking at test data.

The `oos_hard` figure is the number to trust: the first two sets were written in the same style as the training examples, so they flatter the model. Adding the threshold on top of v2 buys about 12 points on `oos_hard`, at the cost of refusing 5% of valid messages (answered messages are then 95.3% accurate). Which operating point is right depends on whether a wrong answer or a refusal is more expensive for the application.

### Where the model still fails

With free generation, v1 makes 35 errors on the 400 messages, and 29 of them are also wrong for Gemini. Most are near-synonym classes in the Banking77 label set, for example `declined_transfer` vs `failed_transfer`, `top_up_reverted` vs `top_up_failed`, and `card_arrival` vs `card_delivery_estimate`. Some gold labels are themselves noisy (one test label contains a literal question mark: `reverted_card_payment?`). The ceiling on this benchmark is therefore below 100%. Details are in `results/error_analysis.txt`.

## Screenshots

In-scope and out-of-scope messages in the Gradio demo.

### Desktop

<p align="center">
  <img src="docs/pc_card_arrival_demo.png" width="800" alt="Card arrival question classified as card_arrival">
</p>
<p align="center">
  <img src="docs/pc_lost_phone_demo.png" width="800" alt="Lost phone question">
</p>
<p align="center">
  <img src="docs/pc_twice_transaction_demo.png" width="800" alt="Transaction charged twice">
</p>

### Mobile

<p align="center">
  <img src="docs/ph_card_arrival_demo.jpg" width="230" alt="Card arrival on mobile">
  <img src="docs/ph_fail_transaction_demo.jpg" width="230" alt="Failed transaction on mobile">
  <img src="docs/ph_payment_cancel_demo.jpg" width="230" alt="Payment cancel on mobile">
</p>

## How it works

- **Data.** [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (CC BY 4.0): 10,003 training messages and 77 intents. For v1, 500 are held out for validation, leaving 9,503 for training. For v2, the 369 out-of-scope examples are added first and a new stratified 500-message validation split is held out, leaving 9,872 for training. The 400-message test set is a fixed sample of the official test split and is never used for training or for choosing thresholds.
- **Model.** [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) with LoRA through Hugging Face PEFT: rank 16, alpha 32, dropout 0.05, applied to all attention and MLP projections (q, k, v, o, gate, up, down).
- **Prompt and training format.** A fixed plain prompt (`Classify the banking customer message into one intent.` / `Message: ...` / `Intent:`) followed by the label. Loss is computed only on the label tokens (prompt tokens are masked), and an end-of-sequence token follows the label so generation stops.
- **Training settings (v2).** 9,872 examples, 3 epochs, learning rate 2e-4, batch size 16, 55 warmup steps, seed 42, trained on a free Kaggle T4. Final validation loss 0.068.
- **Inference.** Two modes. *Free generation* has the model write a label, which is matched against the valid labels (anything else counts as invalid). *Constrained label scoring* (used by the demo) scores the full answer for every valid label (77 for v1, 78 for v2 with `out_of_scope`) and returns the best one. Optional rejection compares the score of the chosen label against tau.
- **Demo.** A Gradio app in `app/` shows the status, the predicted intent and a response message.

## Run it

Requirements: Python 3.11 and [uv](https://docs.astral.sh/uv/). No GPU is needed for inference.

```bash
git clone https://github.com/ipartzix/banking-intent-intelligence.git
cd banking-intent-intelligence
uv sync
uv run pytest
```

The trained model is on the Hub: [ipartzix/qwen3-0.6b-banking-intent](https://huggingface.co/ipartzix/qwen3-0.6b-banking-intent) (the v2 model). To run the demo locally:

```bash
uv run python app/app.py
```

The `banking-intent` command covers the pipeline:

```bash
# Rebuild the fixed 400-message test set
uv run banking-intent make-testset

# Score the Gemini baseline (needs GEMINI_API_KEY in .env)
uv run banking-intent baseline

# Train LoRA (needs the training extras; a GPU is recommended, I used a free Kaggle T4)
uv sync --extra train
uv run banking-intent train --frac 1.0 --epochs 3 --lr 2e-4 --seed 42 --out outputs/lora_100
# v2: add the out-of-scope examples
uv run banking-intent train --oos data/oos_train.txt --out outputs/lora_100_oos

# Evaluate an adapter on the 400 test messages (free generation)
uv run banking-intent evaluate --adapter outputs/lora_100 --name 100
```

v2 results use constrained label scoring and the out-of-scope sets, which run as modules:

```bash
uv run python -m banking_intent.eval_v2             # score v2 on test and out-of-scope sets
uv run python -m banking_intent.summarize_v2        # v2 accuracy, OOS recall, tau rule
uv run python -m banking_intent.threshold_analysis  # coverage vs rejection trade-off
uv run python scripts/plot_scaling.py               # results/scaling.png
```

Training was done on Kaggle (free T4); see `notebooks/kaggle_train.ipynb`.

Repository layout:

```text
app/                 Gradio demo
data/                labels, out-of-scope sets, 400-message test set
docs/                demo GIFs and screenshots
notebooks/           Kaggle training notebook
results/             metrics, per-message scores, plots, error analysis
scripts/             analysis and checking scripts
src/banking_intent/  data, prompt, training, evaluation, thresholds
tests/               pytest suite
```

Model weights are not in this repository. They are on the Hugging Face Hub.

## Limitations

- **Small test set and one seed.** Each result comes from one training run on 400 test messages, so differences of a few points (including v1 vs v2) are within noise.
- **Different scoring methods.** The Gemini baseline and the free-generation row produce text; the other LoRA rows use constrained label scoring. Compare like with like.
- **Out-of-scope data is hand-written by one person.** `oos_hard` has only 32 messages (95% CI 68-93% for the 84.4% recall), and real users will ask things I did not think of. v1 was evaluated on out-of-scope only with `oos_test`.
- **The threshold trades answers for safety.** Using tau rejects about 5% of valid messages.
- **The Gemini comparison is one prompt.** Zero-shot, one thinking setting, one date. A tuned prompt or a larger model may do better.
- **Latency is a small measurement.** 40 messages on one 4-core CPU, measured on v2 and assumed equal for v1. Gemini's number includes network time.
- **English and Banking77 only.** The label set comes from one dataset and has noisy and overlapping classes. Local banking terms such as UPI and IMPS are not in the training data and have not been evaluated systematically.
- **No hosted demo.** The demo runs locally. A free hosted deployment was not available.

## Licenses and attribution

- Code: MIT (see `LICENSE`).
- Dataset: Banking77, CC BY 4.0 (PolyAI).
- Base model: Qwen3-0.6B, Apache 2.0.
- The project idea is adapted from Aarti Sinha's "ML Project Lab" guide, extended with a data-scaling study, out-of-scope handling, an error analysis and a Gradio demo.

## Author

Partha Paul ([@ipartzix](https://github.com/ipartzix))
