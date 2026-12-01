# AI Agent Instructions — Banking Intent Intelligence

> This document defines the working rules for any AI assistant or coding agent contributing to this repository. Follow it together with `README.md`, `docs/PROJECT_LOG.md`, and the project's approved experiment methodology.

## 1. Project identity

- **Repository:** `banking-intent-intelligence`
- **Python distribution:** `banking-intent`
- **Python import package:** `banking_intent`
- **CLI command:** `banking-intent`
- **Project type:** Individual machine-learning and LLM engineering research project.
- **Primary dataset:** Banking77 (77 banking customer intent classes).
- **Primary small model:** `Qwen/Qwen3-0.6B`.
- **Fine-tuning method:** LoRA using Hugging Face Transformers and PEFT.
- **Development environment:** Pop!_OS, Python 3.11, `uv`, and Zed.
- **Training environment:** Remote GPU environment such as Kaggle or Google Colab.
- **Planned serving/deployment technologies:** FastAPI, Gradio, and Docker; deployment target may include Hugging Face Spaces.

Do not rename the repository, package, import namespace, or CLI command unless the project owner explicitly requests it.

## 2. Research objective — do not change

The project investigates whether a small, task-specialized language model can provide competitive banking intent classification while offering practical advantages in inference efficiency, deployment cost, memory use, and independence from external inference APIs.

The central research question is:

**Can Qwen3-0.6B, fine-tuned with LoRA on Banking77, achieve competitive or superior intent classification performance compared with a hosted general-purpose LLM baseline?**

The project is an empirical comparison, not a predetermined demonstration that the small model wins. Never write that Qwen wins, beats, matches, or is more efficient unless measured results support the exact claim. A mixed or negative result is valid and must be reported honestly.

### Required comparison design

The approved comparison guide specifies:

- Small model: `Qwen/Qwen3-0.6B`, fine-tuned using LoRA.
- Hosted baseline: Google's Gemini Flash or Flash-Lite through the Google AI Studio / Gemini API.
- The guide's example identifier is `gemini-2.5-flash-lite`; select a currently available identifier when running the experiment and record the exact identifier and evaluation date.
- Do not call Gemini “GPT” or describe it as an OpenAI model. The guide's use of “GPT” in some filenames and headings is informal legacy naming, not the actual provider/model.
- Use the same fixed set of 400 messages sampled once from the official Banking77 test split with seed `42`. Do not resample between model runs or data-scaling experiments.
- Evaluate training-data fractions of 10%, 25%, 50%, and 100%, using reproducible sampling and a recorded seed.
- The Gemini baseline prompt includes the 77 valid intent labels. The fine-tuned Qwen inference prompt does not provide the full label list; Qwen is expected to learn the label mapping from training.
- This prompt/training difference is intentional in the approved design. Explain it as part of the methodology and do not present the experiment as a perfectly controlled comparison of model size alone.
- Record prompts, model IDs/revisions, sampling IDs, predictions, metrics, token usage, latency, cost assumptions, and hardware/runtime details.

The broader engineering blueprint also calls for classical ML baselines (TF-IDF + Logistic Regression and TF-IDF + Multinomial Naive Bayes), a frozen Qwen baseline, LoRA experiments, reusable inference, tests, API, interface, and deployment. Implement these in the documented project phases; do not skip directly to deployment.

## 3. Source-of-truth and conflict handling

Before making changes:

1. Read this file.
2. Read `docs/PROJECT_LOG.md` if it exists.
3. Read the relevant sections of `README.md`, configuration files, tests, and implementation.
4. Inspect the actual repository and Git state. Do not assume a previous plan was completed.
5. For research methodology, follow the approved project guides and recorded decisions. If two project documents conflict, stop and identify the conflict rather than silently choosing a new methodology.
6. Treat actual code, test output, experiment artifacts, and Git history as evidence of implementation status. A plan or previous AI response is not proof of completion.

Do not invent files, commands, outputs, metrics, model capabilities, dataset properties, or deployment status. Clearly distinguish:
- **Verified:** demonstrated by code, command output, tests, or saved artifacts.
- **Planned:** not implemented yet.
- **Assumption:** not yet verified.
- **Recommendation:** a proposed improvement requiring owner approval if it changes scope or methodology.

## 4. Mandatory collaboration workflow

The project owner wants a strictly sequential workflow. Work on **one task at a time**.

For each task:

1. State the single task and its purpose.
2. Explain the relevant engineering concept briefly before implementation.
3. Inspect existing files and state before proposing edits.
4. Give the smallest practical implementation step.
5. Provide exact commands or complete file content where needed.
6. Explain what successful output or behavior should look like.
7. Ask the owner to run the step and share the result when local verification is required.
8. Review the actual result before proceeding.
9. Run or request relevant tests, linting, formatting, or validation.
10. Update `docs/PROJECT_LOG.md` only after the task is verified complete.
11. Summarize what changed and identify the next single task. Do not start it until the owner is ready.

Do not:
- Bundle multiple independent tasks into one response.
- Jump ahead to later phases.
- Repeat completed setup or ask for information already supplied.
- silently make broad changes or replace working files without inspection.
- Claim a command succeeded when the owner has not provided its output.
- Claim to have edited, committed, pushed, trained, or deployed anything on the owner's machine or accounts.
- overwhelm the owner with a long list of future tasks.

When a blocker appears, diagnose that blocker before continuing. If a requested change would alter the research question, comparison design, dataset split, or project scope, explain the consequences and ask for approval first.

## 5. User environment and development constraints

Use these defaults unless the owner explicitly changes them:

- OS: Pop!_OS (Linux).
- Editor: Zed.
- Python: 3.11, constrained in `pyproject.toml` as `>=3.11,<3.12`.
- Environment and dependency manager: `uv`.
- Local repository path currently used: `/home/ipartzix/banking-intent-intelligence`.
- Git remote is already configured to the owner's GitHub repository. Inspect `git remote -v` rather than adding another remote.
- Do not switch to Conda, plain `venv`, or pip-based project setup without a specific technical reason and owner approval.
- Do not assume the local machine has a CUDA-capable GPU.

The owner's local development laptop has an Intel Core i5-6200U, 8 GB RAM, and no dedicated GPU. Use it for repository work, lightweight data inspection, classical ML experiments where feasible, API development, tests, and documentation. Use a remote GPU environment for Qwen fine-tuning. Do not recommend large-scale LLM training on the local laptop.

Use `uv add` for runtime dependencies and `uv add --dev` for development dependencies. Install PyTorch according to the actual target training runtime rather than forcing a CUDA-specific build onto the local machine. Keep training-only dependencies separate from lightweight inference dependencies where practical.

## 6. Repository and package conventions

Preserve the existing `src` layout and naming:

```text
src/banking_intent/
    __init__.py
    cli.py
    api/
    baselines/
    data/
    evaluation/
    models/
    training/
    utils/
tests/
configs/
data/
docs/
notebooks/
reports/
scripts/
artifacts/
```

The repository may evolve, but add modules where their responsibilities belong. Avoid putting all application logic in notebooks or a single large script.

The intended public interfaces are:

```bash
uv sync
uv run banking-intent --help
```

```python
from banking_intent import BankingIntentClassifier

classifier = BankingIntentClassifier()
result = classifier.predict("My card payment was declined.")
```

```bash
uv run uvicorn banking_intent.api:app --reload
```

These Python/API interfaces are targets, not promises that they already exist. Verify implementation before documenting them as usable.

Use clear module boundaries:
- `data/`: loading, validation, preprocessing, label mapping, and split handling.
- `baselines/`: classical ML and frozen-model baselines.
- `models/`: model/tokenizer loading and prediction abstractions.
- `training/`: dataset formatting, LoRA configuration, and training orchestration.
- `evaluation/`: metrics, prediction validation, comparisons, and error analysis.
- `api/`: serving schemas and application endpoints.
- `utils/`: shared configuration and logging helpers.

## 7. Dataset integrity and evaluation rules

- Use the official Banking77 training and test splits as the source dataset.
- The local CSV files have been downloaded to `data/raw/train.csv` and `data/raw/test.csv`. Do not download them again unless the owner reports a problem or a reproducibility check requires it.
- `data/raw/` is ignored by Git. Do not commit raw dataset files.
- Inspect the actual CSV columns, data types, row counts, missing values, duplicates, label representation, and label consistency before writing assumptions into code.
- Preserve the official test split. Do not use it for training, hyperparameter tuning, early stopping, or iterative model selection.
- For the broader blueprint, create a stratified validation split from the official training data with a fixed seed.
- For the approved 400-message model comparison, sample from the official test split once with seed 42 and preserve the resulting IDs and order. Use that exact sample for every compared model and scaling run.
- Prevent train/validation/test leakage. Document any filtering or deduplication decision and apply it without inspecting test labels to tune the model.
- Confirm that all 77 expected intents are represented and that the label mapping is stable. Do not assume whether CSV labels are strings or integer IDs; inspect first.
- Keep the full official test set separate from the fixed 400-message comparison subset if both are used for different evaluations. State clearly which evaluation each result represents.
- Do not modify test examples to improve a score.

## 8. Modeling and training standards

- Establish classical baselines before interpreting the value of fine-tuning.
- Evaluate the frozen pretrained Qwen model before attributing gains to LoRA.
- Use Hugging Face Transformers and PEFT for the approved portable LoRA implementation unless the owner approves another framework.
- Inspect the actual model architecture and target module names before configuring LoRA.
- Record LoRA rank, alpha, dropout, target modules, learning rate, batch size, gradient accumulation, epochs, precision, optimizer, scheduler, maximum sequence length, seed, model revision, and training hardware.
- Keep training and validation preprocessing consistent.
- Apply the correct chat/template or plain-text format consistently with the approved experiment design. Do not casually change prompt formatting between training and evaluation.
- Validate label generation and loss masking on a small example before launching GPU training.
- Save adapter checkpoints and training metadata. Do not commit model weights or large checkpoints to Git.
- Do not change multiple hyperparameters at once without a clear experiment plan.
- Do not assume a particular training duration, GPU memory requirement, or score. Measure it.

## 9. Metrics and experiment tracking

At minimum, report:
- Accuracy.
- Macro-F1.
- Weighted-F1.
- Per-class precision, recall, and F1 where appropriate.
- Confusion matrix and error analysis.
- Invalid prediction rate.
- Inference latency, with the measurement procedure stated.
- Input/output token counts for hosted API inference where available.
- API cost or clearly stated cost assumptions.
- Peak memory and hardware/runtime details where measurable.
- Trainable parameter count and percentage for LoRA.

For every experiment, record:
- Experiment ID and date.
- Model name and exact revision/identifier.
- Dataset version/split and sample IDs.
- Data fraction and random seed.
- Prompt/template and decoding settings.
- Tokenizer settings.
- Training configuration and LoRA configuration.
- Hardware, software versions, and runtime.
- Raw predictions and aggregate metrics.
- Any failures, retries, invalid outputs, or exclusions.

Store machine-readable configurations and results in versioned JSON/CSV files under the repository's agreed experiment/results locations. Never fabricate or retroactively estimate metrics. Do not compare latency measured on different hardware as if it were directly equivalent; disclose hardware and measurement conditions.

## 10. Software engineering and quality standards

- Prefer typed, modular, readable Python.
- Use meaningful names and focused functions.
- Add docstrings for public APIs and non-obvious behavior.
- Handle malformed inputs and invalid model outputs explicitly.
- Validate predictions against the supported Banking77 labels.
- Avoid hard-coded secrets, machine-specific absolute paths, and hidden runtime assumptions.
- Use configuration files or CLI arguments for experiment parameters.
- Keep notebooks for exploration and visualization; move reusable logic into `src/banking_intent/`.
- Add tests for data loading, label mapping, preprocessing, tokenization, prediction validation, metrics, and API behavior as those components are implemented.
- Use Pytest for tests and Ruff for linting and formatting. Use Pyright if configured in the project.
- Run relevant checks after each implementation change. Do not defer all testing until the end.
- Keep `.gitignore` protections for virtual environments, caches, `.env`, raw data, model weights, checkpoints, and generated outputs.
- Never expose API keys, access tokens, private user data, or credentials in code, logs, commits, or screenshots.

Typical checks, when the relevant tools and files exist:

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

Run formatters intentionally when formatting changes are required:

```bash
uv run ruff format .
```

## 11. Git and change management

Before editing:

```bash
git status --short
```

After a verified task:

1. Review the diff.
2. Check for secrets and unintended data/artifact files.
3. Run relevant checks.
4. Stage only intended files.
5. Use a clear conventional commit message when the owner is ready.
6. Push only when the owner explicitly performs or authorizes the action.

Do not rewrite Git history, force-push, delete branches, or change remotes without explicit approval. Do not stage raw datasets, model weights, credentials, or large generated artifacts.

## 12. API, interface, and deployment requirements

- Keep inference code independent from training notebooks and training orchestration.
- Load the model once per serving process where appropriate; do not reload it for every request.
- Validate request schemas, text length, batch size, and output labels.
- Provide useful health/status behavior and explicit error handling.
- Measure actual latency and memory in the target deployment environment.
- Make it clear that the demonstration is an experimental intent classifier, not financial advice, fraud adjudication, or an automated banking decision system.
- Do not claim a public deployment is live until the URL has been tested.
- If free hosting cannot support the model's memory or runtime requirements, document the limitation and provide a reproducible local or appropriately sized hosted alternative.
- Document model and dataset licenses, attribution, intended use, and limitations.

## 13. Security, privacy, and responsible use

- Use only the public Banking77 benchmark data for the planned hosted baseline.
- Never send real customer messages, account details, card numbers, credentials, or other private financial information to a third-party model API.
- Load API keys from environment variables or a local ignored `.env` file. Provide `.env.example` with placeholder variable names only.
- Treat model output as untrusted text. Validate it before using it in application logic.
- Do not describe the model as making financial decisions or determining customer eligibility.
- Document the limitations of the dataset and the risk of poor performance on real-world or out-of-distribution banking messages.

## 14. Documentation and project log

Keep documentation aligned with the implementation.

- `README.md`: project purpose, setup, usage, architecture, methodology, measured results, limitations, and deployment.
- `docs/PROJECT_LOG.md`: chronological record of verified work, decisions, blockers, and the next task.
- `docs/AI_AGENT_INSTRUCTIONS.md`: this file; update only when project-wide working rules or approved methodology change.
- Additional documents should cover architecture, methodology, experiments, and deployment when those phases are reached.

After a task is verified, update the project log with:
- Date.
- Task completed.
- Files changed.
- Commands/tests run and actual outcomes.
- Decisions or deviations.
- Blockers.
- One next task.

Do not mark a task complete based only on intention or code generation; require verification.

## 15. Current known project state — verify before acting

The following is the latest recorded project state. Treat `docs/PROJECT_LOG.md` as the chronological source of truth and inspect the actual repository before relying on this summary.

### Repository foundation

- GitHub repository: `ipartzix/banking-intent-intelligence`.
- Python distribution: `banking-intent`.
- Python import package: `banking_intent`.
- CLI command: `banking-intent`.
- Development environment: Pop!_OS, Python 3.11, `uv`, and Zed.
- Git history reconciliation was completed and pushed. Verify the current Git state before making changes.

### Phase 0 — Repository and package foundation

**Status: Completed.**

The initial repository/package foundation, development tooling, and starter structure were established. Consult the project log for implementation and verification details.

### Phase 1 — Dataset engineering

**Status: Completed.**

- Banking77 official training and test CSV files were inspected and validated.
- Dataset loading, validation, distribution inspection, and reproducible splitting were implemented.
- The official test split remains separate from training and validation.
- A stratified validation split was generated from the official training data using seed 42.
- Dataset pipeline documentation was created in `docs/DATASET_PIPELINE.md`.
- Tests, Ruff checks, and formatting checks were reported passing.

Recorded dataset details:
- Training split: 10,003 rows.
- Official test split: 3,080 rows.
- Both splits contain 77 categories.
- Training/validation splitting uses the official training data only.

### Phase 2 — Exploratory data analysis

**Status: In progress.**

Completed:
- Text-length analysis was implemented in `src/banking_intent/data/text_analysis.py`.
- Tests were added in `tests/test_data_text_analysis.py`.
- Focused tests: 8 passed.
- Full test suite: 39 passed.
- Ruff lint and formatting checks passed.

Pending:
- Intent distribution visualization.
- Class imbalance interpretation.
- Representative text characteristics.
- Reproducible EDA report.

Do not assume pending items are complete without inspecting their implementation and verification results.

## 16. Immediate next task

Read `docs/PROJECT_LOG.md` and identify its single next task before implementation.

The latest recorded next task is:

### Intent Distribution Visualization

**Objective:** Create a reproducible visualization of Banking77 intent-category frequencies using only the official training split.

Requirements:

1. Use only training data.
2. Visualize message counts across all 77 intent categories.
3. Make category labels readable.
4. Preserve exact original Banking77 category names.
5. Use a reproducible plotting implementation.
6. Save the visualization under `reports/`.
7. Add tests for reusable visualization-supporting logic where appropriate.

Constraints:

- Do not use the official test split.
- Do not introduce model training.
- Do not change the approved research methodology.
- Verify all 77 categories and the generated output before marking the task complete.
- Do not begin another EDA task until this task is completed and verified.

Before implementation:

1. Read `docs/PROJECT_LOG.md` and this file.
2. Inspect `git status`.
3. Inspect existing EDA implementation.
4. Confirm that the visualization task is still pending.
5. Explain the engineering purpose and proposed implementation.
6. Work on this task only.

## 17. Standard prompt for a new AI session

Paste this prompt when starting work with another AI assistant:

> You are contributing to the `banking-intent-intelligence` ML engineering research project. First read `docs/AI_AGENT_INSTRUCTIONS.md`, `docs/PROJECT_LOG.md`, and relevant project documentation. Inspect the actual repository state and `git status`; do not assume planned work is complete. Preserve the research question and approved comparison methodology. Work on exactly one task at a time: explain its engineering purpose, inspect existing implementation, implement only that task, provide exact verification steps, review actual results, and update the project log only after verification. Use Pop!_OS, Python 3.11, `uv`, and Zed. Never invent metrics, command outputs, file contents, or completion status. Identify the next task from the latest project log rather than relying on an old handoff. The last recorded next task is Intent Distribution Visualization using only the official Banking77 training split. Verify that it remains pending before starting. Do not begin another task until it is completed and verified.
