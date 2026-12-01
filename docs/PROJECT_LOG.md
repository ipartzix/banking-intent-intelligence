# Banking Intent Intelligence — Project Log

**Repository:** `ipartzix/banking-intent-intelligence`
**GitHub:** https://github.com/ipartzix/banking-intent-intelligence
**Last updated:** 1 December 2026
**Current phase:** Phase 2 — Exploratory Data Analysis
**Project status:** Phase 1 — Dataset Engineering completed; Phase 2 — Exploratory Data Analysis pending.

> This document is the chronological engineering record of the project. It records verified implementation, decisions, command results, and the next task. Planned work must not be represented as completed work.

---

## 1. Project Objective

Build an end-to-end banking customer intent classification system using the Banking77 dataset containing 77 intent classes.

The project investigates whether a small, task-specialized language model can provide competitive banking intent classification while offering practical advantages in inference efficiency, deployment cost, memory usage, and independence from external inference APIs.

The central research question is:

**Can Qwen3-0.6B, fine-tuned with LoRA on Banking77, achieve competitive or superior intent classification performance compared with a hosted general-purpose LLM baseline?**

The comparison includes:

- TF-IDF + Logistic Regression.
- TF-IDF + Multinomial Naive Bayes.
- Frozen `Qwen/Qwen3-0.6B`.
- LoRA-fine-tuned `Qwen/Qwen3-0.6B`.
- Google's Gemini Flash or Flash-Lite.

The engineering scope includes reproducible experiments, evaluation, error analysis, inference, API development, UI development, containerization, and deployment.

No model is assumed to be the winner. Conclusions must come from measured results.

---

## 2. Approved Research Methodology

### Dataset

- Dataset: Official Banking77.
- Intent classes: 77.
- Training file: `data/raw/train.csv`.
- Test file: `data/raw/test.csv`.
- Existing local dataset files must be reused unless a specific issue requires reacquisition.

### Training and validation split

| Parameter             | Approved configuration  |
| --------------------- | ----------------------- |
| Source                | Official training split |
| Training portion      | 90%                     |
| Validation portion    | 10%                     |
| Method                | Stratified sampling     |
| Stratification column | `category`              |
| Random seed           | 42                      |
| Official test split   | Untouched               |

### Cross-model evaluation

- Sample exactly 400 messages from the official test split once, using seed `42`.
- Preserve sample IDs and order.
- Use the same 400 examples for every compared model and scaling experiment.
- Evaluate training-data fractions of 10%, 25%, 50%, and 100%.
- Keep the full official test set distinct from the 400-message comparison subset.

### Evaluation limitations

- The 400-example sample averages approximately 5.2 examples per intent class (400 / 77). Per-class metrics will therefore have substantial sampling uncertainty.
- The smallest training classes contain relatively few examples. At the 10% training-data fraction, some classes will have only a small number of training examples, making results for those classes less stable.

### Prompt design

- Gemini receives the 77 valid intent labels in its prompt.
- Fine-tuned Qwen inference does not receive the full label list.
- This difference is intentional in the approved comparison methodology and must be acknowledged when interpreting results.

### Evaluation integrity

- Preserve original Banking77 label strings.
- Compare predictions and reference labels using exact string matching.
- Do not normalize case or punctuation.
- Record model identifiers, revisions, prompts, predictions, metrics, token usage, latency, cost assumptions, hardware, software versions, and failures.
- Never use the official test split for training, tuning, early stopping, or iterative model selection.

---

## 3. Development Environment

| Component                 | Configuration             |
| ------------------------- | ------------------------- |
| Operating system          | Pop!_OS                   |
| IDE                       | Zed                       |
| Python                    | 3.11                      |
| Python version constraint | `>=3.11,<3.12`            |
| Package manager           | `uv`                      |
| Version control           | Git                       |
| Repository hosting        | GitHub                    |
| Local machine             | Dell Latitude 3480        |
| Processor                 | Intel Core i5-6200U       |
| RAM                       | 8 GB                      |
| Dedicated GPU             | Not available             |
| Remote training           | Kaggle GPU / Google Colab |

### Hardware constraints

- Use the local machine for development, data inspection, classical ML where feasible, API development, tests, and documentation.
- Use a remote GPU environment for transformer fine-tuning.
- Avoid unnecessary large GPU-training dependencies locally.
- Never commit raw datasets, model weights, checkpoints, credentials, or secrets.

---

## 4. Technical Decisions

| Component             | Decision                         |
| --------------------- | -------------------------------- |
| GitHub repository     | `banking-intent-intelligence`    |
| Python distribution   | `banking-intent`                 |
| Python import package | `banking_intent`                 |
| CLI                   | `banking-intent`                 |
| Dataset               | Banking77                        |
| Small language model  | `Qwen/Qwen3-0.6B`                |
| Fine-tuning           | LoRA                             |
| Fine-tuning library   | Hugging Face PEFT                |
| Classical baseline 1  | TF-IDF + Logistic Regression     |
| Classical baseline 2  | TF-IDF + Multinomial Naive Bayes |
| Hosted baseline       | Google Gemini Flash / Flash-Lite |
| API                   | FastAPI                          |
| UI                    | Gradio                           |
| Containerization      | Docker                           |
| Deployment target     | Hugging Face Spaces              |
| Dependency management | `uv`                             |

### Dataset-specific decisions

1. Existing official CSV files are reused.
2. A dataset downloader is not currently required.
3. No additional dataset-loading dependency was necessary for the implemented pipeline.
4. Original category strings are preserved exactly.
5. The official test split is read-only.
6. The validation split is generated exclusively from official training data.

Two unusual labels are valid dataset categories:

- `Refund_not_showing_up`
- `reverted_card_payment?`

They must not be normalized.

---

## 5. Chronological Engineering Log

### 25 November 2026 — Project Research Direction

**Task:** Define the project's ML research direction.

**Work recorded:**

- Evaluated potential ML engineering project directions.
- Selected the small-model versus hosted-LLM comparison as the project direction.
- Established Banking77 intent classification as the task.

**Status:** Completed.

### 29 November 2026 — Repository Selection

**Task:** Finalize the project identity.

**Work recorded:**

- Selected `banking-intent-intelligence` as the repository name.
- Established the project direction around Banking77, Qwen, LoRA, classical baselines, and hosted-model comparison.

**Status:** Completed.

### 30 November 2026 — Repository and Package Foundation

**Task:** Establish the Python project and development tooling.

**Work recorded:**

- Created and cloned the GitHub repository.
- Configured the Git remote through SSH.
- Created the initial README.
- Initialized the Python package using `uv init --package`.
- Configured Python 3.11.
- Configured package metadata and CLI entry point.
- Created the initial package structure.
- Installed pytest and Ruff.
- Configured linting, formatting, and tests.
- Created `.gitignore`.
- Verified ignored cache directories.
- Verified CLI help and version commands.

**Verification reported:**

```bash
uv sync
uv run banking-intent --help
uv run banking-intent --version
uv run ruff check .
uv run ruff format --check .
uv run pytest
git check-ignore .pytest_cache .ruff_cache
```

Results:

- CLI help displayed correctly.
- CLI version returned `banking-intent 0.1.0`.
- Ruff checks passed.
- Formatting check passed.
- Initial test suite: 1 passed.
- Cache directories were confirmed ignored.

**Git:** Foundation work was committed and pushed according to the owner's earlier confirmation.

**Status:** Completed.

### 1 December 2026 — Banking77 Dataset Validation

**Task:** Implement dataset integrity checks.

**Work performed:**

- Validated the required `text` and `category` columns.
- Checked all 77 categories in both splits.
- Checked missing and empty values.
- Checked duplicate rows and messages.
- Checked train/test category consistency.
- Checked exact train/test text overlap.
- Preserved original label strings.
- Kept source CSV files unchanged.

**Files:**

- `src/banking_intent/data/validation.py`
- `tests/test_data_validation.py`

**Verification reported:**

- Validation checks: 18 passed, 0 failed, 2 informational warnings.
- Ruff linting and formatting passed.
- Tests passed at the corresponding implementation stage.

**Decision:** Preserve unusual labels rather than normalizing them.

**Status:** Completed.

### 1 December 2026 — Reusable Dataset Loader

**Task:** Implement reusable local dataset loading.

**Work performed:**

- Implemented loading of the existing official training and test CSV files.
- Added tests for successful loading, missing files, and source-file preservation.

**Files:**

- `src/banking_intent/data/loader.py`
- `tests/test_data_loader.py`

**Verified dataset dimensions:**

- Training: 10,003 messages.
- Test: 3,080 messages.
- Both splits: 77 categories.

**Decision:** Reuse existing CSV files; no downloader or additional loading dependency.

**Status:** Completed.

### 1 December 2026 — Class Distribution Analysis

**Task:** Implement class-frequency and imbalance analysis.

**Work performed:**

- Implemented per-category frequency analysis.
- Added minimum, maximum, mean, median, and imbalance ratio calculations.
- Added distribution tests.

**Files:**

- `src/banking_intent/data/distribution.py`
- `tests/test_data_distribution.py`

**Verified dataset statistics:**

| Metric              | Training |  Test |
| ------------------- | -------: | ----: |
| Messages            |   10,003 | 3,080 |
| Categories          |       77 |    77 |
| Minimum class count |       35 |    40 |
| Maximum class count |      187 |    40 |
| Mean class count    |   129.91 | 40.00 |
| Median class count  |      127 |    40 |
| Imbalance ratio     |     5.34 |  1.00 |

Smallest training classes:

| Intent                     | Count |
| -------------------------- | ----: |
| `contactless_not_working`  |    35 |
| `virtual_card_not_working` |    41 |
| `card_acceptance`          |    59 |
| `card_swallowed`           |    61 |

Largest training class:

| Intent                     | Count |
| -------------------------- | ----: |
| `card_payment_fee_charged` |   187 |

Additional findings:

- No missing text or category values were detected.
- No duplicate rows or messages were detected within either split.
- No exact text overlap was detected between training and test.
- The official test split contains exactly 40 messages per category.
- `Refund_not_showing_up` has 162 training examples and 40 test examples.
- `reverted_card_payment?` has 161 training examples and 40 test examples.

**Decision:** Do not rebalance or alter the official dataset.

**Status:** Completed.

### 1 December 2026 — Stratified Validation Split

**Task:** Implement a reproducible training/validation split.

**Work performed:**

- Implemented a stratified 90/10 split.
- Used `category` for stratification.
- Used random seed `42`.
- Implemented largest-remainder allocation to obtain exactly 1,001 validation messages.
- Added tests for reproducibility, stratification, disjointness, row accounting, input preservation, and invalid inputs.

**Files:**

- `src/banking_intent/data/splitting.py`
- `tests/test_data_splitting.py`

**Verified integration results:**

| Check                                    |    Result |
| ---------------------------------------- | --------: |
| Training messages                        |     9,002 |
| Validation messages                      |     1,001 |
| Training categories                      |        77 |
| Validation categories                    |        77 |
| Training/validation overlap              |         0 |
| Original training messages accounted for |    10,003 |
| Official test file                       | Unchanged |

**Latest reported verification:**

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
git diff --check
git diff --cached --check
```

Results:

- Ruff: all checks passed.
- Formatting: 22 files already formatted.
- Pytest: 31 passed.
- Real Banking77 integration check: passed.
- Git whitespace checks: passed.

**Status:** Implementation completed.

### 1 December 2026 — Dataset Pipeline Documentation

**Task:** Document the implemented Banking77 dataset pipeline.

**Work completed:**

- Documented the responsibilities of the loader, validator, distribution analyzer, and stratified splitter.
- Documented dataset paths, schema, and observed dimensions.
- Documented validation checks and warning behavior.
- Documented class distribution statistics.
- Explained the stratified 90/10 split, seed 42, and largest-remainder allocation.
- Documented why the official test split must remain untouched.
- Added reproducibility and verification commands.

**File:**

- `docs/DATASET_PIPELINE.md`

**Verification reported by owner:**

- Documentation: 300 lines and seven main sections.
- Required-topic checks: passed.
- Final newline and trailing-whitespace checks: passed.
- `git diff --check`: passed.
- Existing implementation verification: 31 tests passed and Ruff checks passed.
- Dataset validation: 18 passed, 0 failed, 2 warnings.

**Status:** Completed.

**Git:** Documentation and project-log changes remain uncommitted. No commit or push reported.

---

## 6. Current Project State

### Phase 0 — Repository and Package Foundation

**Status: Completed**

Python package, CLI, Git setup, development tooling, and initial tests are established.

### Phase 1 — Dataset Engineering

**Status: Completed.**

| Component                      | Status    |
| ------------------------------ | --------- |
| Dataset loader                 | Completed |
| Dataset validation             | Completed |
| Class distribution analysis    | Completed |
| Stratified validation split    | Completed |
| Tests                          | Passed    |
| Ruff lint and formatting       | Passed    |
| Dataset pipeline documentation | Completed |

**Implemented source files:**

```text
src/banking_intent/data/
├── __init__.py
├── loader.py
├── validation.py
├── distribution.py
└── splitting.py
```

**Implemented tests:**

```text
tests/
├── test_data_loader.py
├── test_data_validation.py
├── test_data_distribution.py
└── test_data_splitting.py
```

### Git state — 1 December 2026

The owner reported:

```text
On branch main
Your branch and 'origin/main' have diverged,
and have 1 and 1 different commits each.

nothing to commit, working tree clean
```

Local commit:

```text
42456dd feat(data): implement Banking77 dataset pipeline
```

Remote commit:

```text
93bcb78 feat(data): implement Banking77 dataset pipeline
```

Both commit trees were verified as identical:

```text
309a7edb3490be36cc47a3455ff6ffe4254b6a37
309a7edb3490be36cc47a3455ff6ffe4254b6a37
```

**Interpretation:** The local and remote commits contain identical file snapshots but have different commit identities. Branch reconciliation remains pending.

No merge, rebase, reset, force push, or other history-changing operation is recorded as completed.

---

## 7. Next Single Task

### Exploratory Data Analysis of Banking77

**Status:** Pending.

**Objective:** Analyze Banking77 text characteristics and intent distributions to inform subsequent baseline modeling.

The EDA task will cover:

1. Text length statistics and distributions.
2. Intent frequency visualization.
3. Class imbalance interpretation.
4. Representative text characteristics.
5. A reproducible EDA report saved under `reports/`.

Use the training data for exploratory analysis. Keep the official test split out of model development and tuning.

Do not begin classical ML baseline implementation until EDA is completed and documented.

---

## 8. Future Work Sequence

The following is the high-level project sequence, not a claim that these tasks have been implemented.

1. Exploratory data analysis.
2. Classical ML baselines.
3. Frozen Qwen baseline.
4. LoRA fine-tuning.
5. Model evaluation and error analysis.
6. Controlled comparison experiments.
7. Reusable inference and FastAPI.
8. Gradio interface and Docker.
9. Hugging Face deployment.
10. Final research and engineering documentation.

Each phase must be approached sequentially and verified before moving forward.

---

## 9. Future Log Update Rules

For every meaningful development task:

- Append a chronological session entry.
- Record the actual date.
- State the task and engineering objective.
- Record work performed and exact files changed.
- Record commands actually executed.
- Record actual verification output.
- Record relevant decisions and issues.
- Record Git commit and push status only when confirmed.
- Identify exactly one next task.

Use these status values:

- **In Progress:** Work has started but is not fully verified.
- **Completed:** Implementation and required verification have succeeded.
- **Blocked:** Work cannot proceed because an unresolved dependency or issue exists.
- **Pending:** Work has not started.

Never invent results, file contents, metrics, commit hashes, or deployment status.

Update an existing entry when continuing the same task. Do not create duplicate entries for the same work session.

Keep this file as the engineering history and current-state record. Keep stable agent operating rules in `AI_AGENT_INSTRUCTIONS.md`.
