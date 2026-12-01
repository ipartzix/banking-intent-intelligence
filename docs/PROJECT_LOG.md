# Banking Intent Intelligence — Project Log & AI Handoff

**Repository:** `ipartzix/banking-intent-intelligence`
**Project status:** Foundation setup completed; dataset engineering pending.
**Last updated:** 30 November 2026PROJECT_LOG.md
**Purpose:** Maintain project history, technical decisions, progress, and context for future AI-assisted development.

---

## 1. Project Overview

**Project name:** Banking Intent Intelligence
**Repository:** `https://github.com/ipartzix/banking-intent-intelligence`

### Objective

Build an end-to-end banking customer intent classification system using:

- Banking77 dataset (77 intent classes).
- Qwen3-0.6B as the small language model.
- LoRA fine-tuning using Hugging Face PEFT.
- Classical ML baselines for comparison.
- Model evaluation and error analysis.
- FastAPI for inference API.
- Gradio for the user interface.
- Docker for containerization.
- Hugging Face for model hosting and deployment.

The project should demonstrate practical ML engineering skills, not just model training.

### Main experimental direction

Compare classical ML approaches and a small fine-tuned language model. Evaluate the effect of LoRA fine-tuning and dataset size on classification performance.

---

## 2. Development Environment

| Component          | Configuration       |
| ------------------ | ------------------- |
| Operating system   | Pop!\_OS            |
| IDE                | Zed                 |
| Python             | 3.11                |
| Package manager    | uv                  |
| Version control    | Git                 |
| Repository hosting | GitHub              |
| Local machine      | Dell Latitude 3480  |
| Processor          | Intel Core i5-6200U |
| RAM                | 8 GB                |
| Dedicated GPU      | Not available       |

### Hardware constraints

- Use the local machine for development, classical ML, data inspection, testing, API development, and documentation.
- Use Kaggle GPU or Google Colab for transformer fine-tuning.
- Avoid unnecessarily installing heavy GPU training dependencies locally.
- Do not commit datasets, model weights, or checkpoints to Git.

---

## 3. Naming Conventions

| Component           | Name                          |
| ------------------- | ----------------------------- |
| GitHub repository   | `banking-intent-intelligence` |
| Python distribution | `banking-intent`              |
| Python package      | `banking_intent`              |
| CLI command         | `banking-intent`              |

---

## 4. Technical Decisions

| Area                   | Decision                     |
| ---------------------- | ---------------------------- |
| Dataset                | Banking77                    |
| Base model             | `Qwen/Qwen3-0.6B`            |
| Fine-tuning            | LoRA                         |
| Fine-tuning library    | Hugging Face PEFT            |
| Classical baseline     | TF-IDF + Logistic Regression |
| Additional baseline    | Multinomial Naive Bayes      |
| API                    | FastAPI                      |
| UI                     | Gradio                       |
| Containerization       | Docker                       |
| Experiment environment | Kaggle GPU / Google Colab    |
| Deployment target      | Hugging Face Spaces          |
| Development workflow   | GitHub + uv                  |

These are the current project decisions. Any proposed change should be documented before implementation.

---

## 5. Completed Work

### Phase 0 — Repository and Package Foundation

**Status: Completed**

- [x] Selected repository name.
- [x] Created GitHub repository.
- [x] Cloned repository locally.
- [x] Connected Git remote through SSH.
- [x] Created initial README.
- [x] Committed and pushed README to GitHub.
- [x] Initialized Python package using `uv init --package`.
- [x] Installed Python 3.11 through uv.
- [x] Pinned Python 3.11.
- [x] Configured project metadata in `pyproject.toml`.
- [x] Configured CLI entry point.
- [x] Created package initialization file.
- [x] Created initial package test.
- [x] Installed pytest and Ruff as development dependencies.
- [x] Configured Ruff linting and formatting.
- [x] Configured pytest.
- [x] Created `.gitignore`.
- [x] Verified cache directories are ignored.
- [x] Created initial source package structure.
- [x] Created data and artifacts placeholders.
- [x] Verified CLI help command.
- [x] Verified CLI version command.
- [x] Verified formatting and lint checks.
- [x] Verified initial test suite.

### Verification results

Commands executed successfully:

```bash
uv sync
uv run banking-intent --help
uv run banking-intent --version
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Observed results:

- CLI help displayed correctly.
- CLI version returned `banking-intent 0.1.0`.
- Ruff checks passed.
- Formatting check passed.
- Pytest: 1 test passed.

Git ignore verification:

```bash
git check-ignore .pytest_cache .ruff_cache
```

Both directories were confirmed ignored.

### Git status

The initial README commit was completed and pushed.

The Python package foundation was subsequently staged, committed, and pushed to `main`. The user confirmed completion.

**Note:** The exact second commit hash has not been recorded in this log.

---

## 6. Current Repository Structure

```text
banking-intent-intelligence/
│
├── artifacts/
│   └── .gitkeep
│
├── configs/
│
├── data/
│   └── README.md
│
├── docs/
│
├── notebooks/
│
├── reports/
│
├── scripts/
│
├── src/
│   └── banking_intent/
│       ├── __init__.py
│       ├── cli.py
│       │
│       ├── api/
│       │   └── __init__.py
│       │
│       ├── baselines/
│       │   └── __init__.py
│       │
│       ├── data/
│       │   └── __init__.py
│       │
│       ├── evaluation/
│       │   └── __init__.py
│       │
│       ├── models/
│       │   └── __init__.py
│       │
│       ├── training/
│       │   └── __init__.py
│       │
│       └── utils/
│           └── __init__.py
│
├── tests/
│   └── test_package.py
│
├── .gitignore
├── .python-version
├── README.md
├── pyproject.toml
└── uv.lock
```

This is the initial structure. Update it whenever new modules or files are introduced.

---

## 7. Current Package Configuration

### Python package

- Distribution: `banking-intent`
- Import: `banking_intent`
- Version: `0.1.0`
- Python requirement: `>=3.11,<3.12`
- Build backend: `uv_build`

### CLI entry point

```toml
[project.scripts]
banking-intent = "banking_intent.cli:main"
```

### Development tools

- pytest
- Ruff

### Ruff configuration

- Line length: 88
- Target Python: 3.11
- Enabled rules: E, F, I, UP

---

## 8. Pending Work

### Phase 1 — Dataset Engineering

**Status: Not started**

- [ ] Add Banking77 dataset loading dependency.
- [ ] Implement dataset download module.
- [ ] Load the official Banking77 dataset.
- [ ] Inspect train and test splits.
- [ ] Validate all 77 intent classes.
- [ ] Inspect class distribution.
- [ ] Analyze duplicate messages.
- [ ] Perform data quality checks.
- [ ] Preserve the official test split.
- [ ] Create reproducible validation data if required.
- [ ] Add dataset loading and validation tests.
- [ ] Document the dataset pipeline.

**Planned first implementation file:**

```text
src/banking_intent/data/download.py
```

### Phase 2 — Exploratory Data Analysis

- [ ] Dataset statistics.
- [ ] Intent distribution visualization.
- [ ] Text length analysis.
- [ ] Duplicate analysis.
- [ ] Class imbalance analysis.
- [ ] Save EDA findings in reports.

### Phase 3 — Classical ML Baselines

- [ ] TF-IDF + Logistic Regression.
- [ ] Multinomial Naive Bayes.
- [ ] Validation and test evaluation.
- [ ] Save baseline metrics.

### Phase 4 — Transformer Baseline

- [ ] Load Qwen3-0.6B.
- [ ] Implement inference pipeline.
- [ ] Establish frozen-model baseline.
- [ ] Evaluate performance.

### Phase 5 — LoRA Fine-Tuning

- [ ] Configure training environment.
- [ ] Prepare GPU training notebook.
- [ ] Implement LoRA configuration.
- [ ] Train model.
- [ ] Save adapter and configuration.
- [ ] Record training parameters.

### Phase 6 — Model Evaluation

- [ ] Accuracy.
- [ ] Macro-F1.
- [ ] Weighted-F1.
- [ ] Precision and recall.
- [ ] Confusion matrix.
- [ ] Per-intent performance.
- [ ] Inference latency.
- [ ] Memory usage.
- [ ] Trainable parameter count.

### Phase 7 — Experiment Comparison

- [ ] Compare classical baselines.
- [ ] Compare frozen Qwen and LoRA.
- [ ] Compare LoRA ranks.
- [ ] Compare training data sizes.
- [ ] Analyze failure cases.
- [ ] Document findings.

### Phase 8 — Inference and API

- [ ] Build reusable prediction interface.
- [ ] Implement FastAPI endpoints.
- [ ] Add input validation.
- [ ] Add API tests.
- [ ] Document API usage.

### Phase 9 — UI and Deployment

- [ ] Build Gradio interface.
- [ ] Create Docker configuration.
- [ ] Prepare Hugging Face model repository.
- [ ] Deploy application.
- [ ] Test deployed inference.

### Phase 10 — Final Documentation

- [ ] Architecture documentation.
- [ ] Installation instructions.
- [ ] Training instructions.
- [ ] Evaluation report.
- [ ] Deployment guide.
- [ ] Model limitations.
- [ ] Final README.

---

## 9. Important Engineering Rules

1. Keep the project modular and maintainable.
2. Prefer reusable Python modules over notebook-only implementations.
3. Use notebooks primarily for experimentation and analysis.
4. Use `uv` for dependency management.
5. Maintain Python 3.11 compatibility.
6. Add tests for important functionality.
7. Run Ruff and pytest before committing.
8. Do not commit datasets, model weights, or checkpoints.
9. Keep experiments reproducible through fixed random seeds and recorded configurations.
10. Preserve the official test set for final evaluation.
11. Do not install large training dependencies locally without a clear requirement.
12. Document important architectural and experimental decisions.
13. Do not mark a task complete until it has been implemented and verified.

---

## 10. Instructions for the Next AI Agent

You are assisting with the development of the `banking-intent-intelligence` project.

Before making changes:

1. Read this project log.
2. Inspect the current repository structure and relevant source files.
3. Check Git status before editing.
4. Continue from the latest completed phase.
5. Do not repeat completed setup steps.
6. Follow the existing technical decisions unless a justified change is proposed.
7. Explain the engineering purpose of each implementation.
8. Provide exact commands for the user to execute on Pop!\_OS.
9. Use `uv`, Python 3.11, and Zed as the development environment.
10. Work incrementally and verify each milestone.

### Hardware constraints

The local development machine has 8 GB RAM and no dedicated GPU. Keep local development lightweight. Use Kaggle or Colab for GPU-intensive training.

### Coding expectations

For every new module:

- Explain its responsibility.
- Provide complete implementation code.
- Explain important design decisions.
- Include tests where appropriate.
- Provide execution commands.
- State expected output.
- Verify before moving to the next step.

Do not claim that code or commands succeeded until the user provides verification output.

### Immediate next task

Start Phase 1: Banking77 Dataset Engineering.

Begin by implementing and testing the dataset download and inspection pipeline. Do not jump directly into transformer training.

---

## 11. Session History

| Date        | Work completed                                                    | Status    |
| ----------- | ----------------------------------------------------------------- | --------- |
| 25 Nov 2026 | Project direction and model comparison planning                   | Completed |
| 29 Nov 2026 | Selected final repository name and project direction              | Completed |
| 30 Nov 2026 | GitHub repository and Python package foundation                   | Completed |
| 30 Nov 2026 | CLI, pytest, Ruff, Git ignore, and initial structure verification | Completed |
| 30 Nov 2026 | Package foundation committed and pushed                           | Completed |

Update this table after every meaningful development session.

---

## 12. Update Template for Future Sessions

Append a new entry whenever work is completed.

### Session — YYYY-MM-DD

**Phase:**
**Objective:**

## **Completed:**

## **Files created or modified:**

**Commands executed:**

```bash
# Add relevant commands
```

**Verification:**

- Tests:
- Lint:
- Formatting:
- Other checks:

**Git:**

- Commit:
- Push status:

## **Issues encountered:**

## **Decisions made:**

## **Next task:**

## **Current project status:**
### Session — 2026-12-01

**Phase:** Phase 1 — Dataset Engineering

**Objective:** Implement and verify Banking77 dataset validation using the existing official CSV files.

## Completed

- Implemented dataset loading and validation checks.
- Validated train and test CSV readability and required columns.
- Confirmed 77 categories in both splits.
- Checked missing text and category values.
- Checked duplicate rows and duplicate messages.
- Checked train/test category consistency.
- Checked exact text overlap between train and test.
- Preserved the original label strings.
- Added nine dataset validation tests.

## Files created or modified

- `src/banking_intent/data/validation.py`
- `tests/test_data_validation.py`

## Commands executed

```bash
uv run ruff format .
uv run ruff format --check .
uv run ruff check .
uv run pytest -v
uv run python -m banking_intent.data.validation
git diff --check
git status --short
```

## Verification

- Formatting: Passed — 16 files already formatted.
- Ruff: Passed.
- Tests: 10 passed.
- Dataset validation: 18 passed, 0 failed, 2 warnings.
- Git whitespace check: Passed.

## Issues encountered

- Ruff formatting initially failed; corrected using `uv run ruff format .`.
- Two unusual label strings were reported. They were preserved without normalization.

## Decisions made

- Existing CSV files were used; no unnecessary redownload was performed.
- The official test split was not modified.
- Label normalization remains deferred until the authoritative label representation is confirmed.

## Git

- New files remain untracked.
- No commit or push performed.

## Next task

Pending owner approval: implement the dataset acquisition/loading pipeline described in the project log, without unnecessarily redownloading existing validated CSV files.

## Current project status

Dataset validation implementation completed and verified. Phase 1 remains in progress.



### Session — 2026-12-01

**Phase:** Phase 1 — Dataset Engineering

**Objective:** Implement a reusable local Banking77 dataset loader.

**Completed:**
- [x] Implemented a reusable loader for train and test CSV files.
- [x] Reused the existing CSV parsing implementation.
- [x] Added tests for successful loading.
- [x] Added tests for missing train and test files.
- [x] Verified that loading does not modify source CSV files.
- [x] Confirmed the loader works with the existing official dataset files.

**Files created:**
- `src/banking_intent/data/loader.py`
- `tests/test_data_loader.py`

**Verification:**
- Ruff lint: passed.
- Ruff formatting: passed.
- Pytest: 14 tests passed.
- Actual dataset loading: 10,003 train rows and 3,080 test rows.
- Both splits contain 77 categories.
- `git diff --check`: passed.

**Dependencies:** No new dependencies added.

**Git:**
- Commit: Not created.
- Push: Not performed.

**Issues encountered:** None.

**Decision:** Reuse the existing local CSV files. Do not redownload the dataset.

**Next task:** Begin dataset exploratory analysis, starting with class distribution.

**Current project status:** Dataset loading and validation implemented and verified. Exploratory analysis remains pending.


