# GEPA + Inspect AI Integration

Automatic system-prompt optimization for Inspect AI tasks using [GEPA](https://github.com/gepa-ai/gepa) (Genetic-Pareto).

## Results

### AIME (competition math)

| Prompt | Validation accuracy (n=20) | Test accuracy (AIME 2025, n=30) |
|--------|-----------------------------|----------------------------------|
| Seed prompt | 0.65 | 0.5667 |
| GEPA-selected prompt (`aime/best_prompt.txt`) | 0.60 | 0.5000 |

The final scaled AIME run used `20` train problems, `20` validation problems, `30` test problems,
and an `80`-call GEPA budget. That run completed end-to-end, generated `4` candidates over
`92` total metric calls, and GEPA selected candidate `3` on validation. We promoted that selected
prompt into `aime/best_prompt.txt`, because the deliverable asks for the best prompt found during the run.

However, the final fresh held-out recheck did **not** beat seed: the selected prompt improved the in-search
validation aggregate (`0.60` vs `0.50` inside GEPA) but underperformed the seed prompt on the final fresh
test recheck (`0.50` vs `0.5667`). We therefore count AIME as a successful integration and optimization
run, but not as a convincing prompt-improvement result.

The authoritative retained AIME deliverables are `aime/best_prompt.txt` and
`aime/best_prompt_trace.txt`. The original `aime/run_final_scaled/` work directory was transient and is
not required for the submitted deliverable.

### APPS (Python programming, interview level)

| Prompt | Validation accuracy (n=24) | Test accuracy (n=30) |
|--------|-----------------------------|----------------------|
| Seed prompt (fresh baseline) | 0.4583 | 0.3667 |
| Retained APPS prompt (`apps/best_prompt.txt`, same text as seed) | 0.5833 | 0.3667 |

The authoritative APPS artifacts are in `apps/run_scaled_step5/`. On March 27, 2026, the final APPS run
used `16` train problems, `24` validation problems, `30` test problems, a `96`-call GEPA budget,
reflection minibatch size `6`, and `2` workers.

`apps/run_scaled_step5/result.json` shows that GEPA exhausted the search budget but retained only
candidate `0`; `candidates.json` contains just the seed-contract prompt. We therefore promoted that exact
prompt into `apps/best_prompt.txt`.

The post-run fresh recheck in `apps/run_scaled_step5/fresh_recheck_summary.json` scored the retained prompt
at `0.5833` validation and `0.3667` test, versus the seed baseline `0.4583` validation and `0.3667` test
from the same run. Because `apps/best_prompt.txt` is identical to the seed prompt and the test accuracy is
unchanged, we do not treat the validation bump as a real prompt improvement. The most defensible reading is
same-prompt evaluation noise on a small binary-scored APPS slice.

Both runs used **GPT-4.1-mini** as the task model and **GPT-5** as the reflection model.

## What We Accomplished

- Built a reusable GEPA↔Inspect bridge in `common/` and validated it on two task adapters instead of hardcoding one benchmark.
- Implemented a custom AIME Inspect task from scratch and a prompt-swappable wrapper around the existing APPS Inspect Evals task.
- Completed end-to-end scaled runs for both tasks and promoted the task-local prompt artifacts in `aime/best_prompt.txt` and `apps/best_prompt.txt`.
- Hardened the runtime around `.env` loading, Hugging Face cache placement, Inspect serialization, and symbolic score coercion.
- Collected retained run artifacts, candidate histories, and recheck summaries that make the final results auditable.

## Architecture

```
common/
  bridge.py          # Generic GEPA↔Inspect evaluator adapter
  specs.py           # TaskSpec / DatasetSplit / RunConfig dataclasses
  optimization.py    # limit_examples(), mean_score()
  logging_utils.py   # tee_output(), write_text()

aime/
  aime_task.py       # Custom Inspect task for AIME
  main.py            # GEPA optimization entrypoint

apps/
  promptable_apps.py # Prompt-swappable wrapper around inspect_evals APPS
  main.py            # GEPA optimization entrypoint
```

## Codebase Walkthrough

### Core architecture (`common/`)

#### `common/specs.py` — The contract
Defines three dataclasses that every task adapter must work with:
- **`TaskSpec`** — the central interface. Each task provides: a name, a factory that creates an Inspect task given a system prompt (`make_prompted_task`), dataset splits, and optional hooks for feedback and example coercion.
- **`DatasetSplit`** — holds train/validation/test example lists.
- **`RunConfig`** — shared CLI config (models, limits, seed prompt).

#### `common/bridge.py` — The GEPA↔Inspect glue (most critical file)
`make_gepa_evaluator()` is the heart of the system. It returns a function with the signature GEPA expects: `(candidate_prompt, example) -> (score, side_info)`. For each call it:
1. Creates an Inspect task with the candidate system prompt injected
2. Replaces the dataset with a single example via `task_with()`
3. Runs `inspect_ai.eval()` behind a **threading lock** (Inspect doesn't support concurrent evals)
4. Extracts a numeric score and structured side-info for GEPA's reflection model

Key detail: `_coerce_score()` handles converting Inspect's various score formats (booleans, symbolic strings like `"C"`/`"I"`, floats) into a uniform `float`. The whole evaluator is dependency-injectable for testing.

#### `common/optimization.py` — Utilities
Two small helpers: `limit_examples()` for slicing datasets, `mean_score()` for averaging an evaluator across examples.

### Task adapters

#### `aime/aime_task.py` — Custom Inspect task (built from scratch)
- Loads AIME problems from HuggingFace (`AI-MO/aimo-validation-aime` for train/val, `MathArena/aime_2025` for test)
- Implements a custom scorer that normalizes answers (strips `\boxed{}`, extracts integers) and does exact match
- `make_aime_spec()` wires everything into a `TaskSpec`
- Feeds reference solutions into GEPA side-info so the reflection model can reason about why answers are wrong

#### `apps/promptable_apps.py` — Wrapper around existing task
- **Wraps** the stock `inspect_evals.apps` task rather than reimplementing it
- Swaps the hardcoded system prompt for a parameterized one
- Subsamples the large APPS dataset into manageable train/val/test slices

### Entrypoints (`aime/main.py`, `apps/main.py`)

Both follow the same pattern:
1. Parse CLI args and build a `RunConfig`
2. Create the `TaskSpec` and GEPA evaluator via the bridge
3. Optionally run a **seed baseline** (evaluate the starting prompt on val+test)
4. Call `gepa.optimize_anything()` with the evaluator, dataset, and search config
5. Save the best prompt and a selection/recheck report as JSON artifacts

The search uses GPT-4.1-mini as the task model and GPT-5 as the reflection model. Both scripts support `--dry-run` for verification without spending API calls.

### Key design insight

The system is built around a clean separation: the **bridge** handles all Inspect mechanics generically, while **task adapters** are thin — they only need to define how to inject a prompt and what the dataset looks like. Adding a new benchmark means implementing one `TaskSpec`, not touching the bridge.

### Generic bridge (`common/`)

The core of the integration is `make_gepa_evaluator()` in `bridge.py`. Given a `TaskSpec` and model name, it returns a function with the signature GEPA expects: `evaluate(candidate_prompt, example) -> (score, side_info)`. Internally it:

1. Creates a fresh Inspect task with the candidate system prompt injected
2. Replaces the dataset with a single example via `task_with()`
3. Runs `inspect_ai.eval()` (serialized via a threading lock, since Inspect does not support concurrent `eval_async` calls)
4. Extracts a scalar score and structured side information for GEPA's reflection model

The `TaskSpec` dataclass is the contract each task adapter must implement: a prompted task factory, dataset splits, optional feedback builder, and optional example coercer. This keeps the bridge fully task-agnostic.

### AIME adapter (`aime/aime_task.py`)

A custom Inspect task built from scratch, as required by the assignment. Key choices:

- **Datasets** mirror the GEPA AIME example: train/validation from `AI-MO/aimo-validation-aime` (shuffled 50/50 split), test from `MathArena/aime_2025`
- **Scorer** normalizes the model's final line (strips `\boxed{}`, extracts integer) and does exact numeric match
- **Strict output format** (`ANSWER: <integer>`) gives GEPA clean binary feedback
- **Reference solutions** from the training dataset are passed to GEPA side-info, giving the reflection model richer material than just "wrong answer"

### APPS adapter (`apps/promptable_apps.py`)

Wraps the existing `inspect_evals.apps` task rather than reimplementing its dataset, scorer, or Docker sandbox. The wrapper:

- Swaps the hardcoded system prompt for a parameterized one
- Subsamples the large dataset into train/val/test slices for cost control
- Keeps the stock scorer and sandbox execution unchanged

## Key Design Decisions

1. **Generic bridge, thin task adapters.** The shared bridge handles evaluation, scoring, logging, and side-info extraction. Task-specific code is limited to prompt injection and dataset selection. Swapping in a new Inspect task requires only implementing a `TaskSpec`.

2. **Serialized Inspect calls.** Inspect AI's `eval_async` does not support concurrent invocations. The bridge uses a threading lock so GEPA's parallel dispatch still works (reflection/proposal logic runs in parallel; only Inspect calls are serialized).

3. **AIME = custom task, APPS = wrapped task.** The assignment explicitly asks for a custom AIME Inspect task but allows reusing the existing APPS task from Inspect Evals. This is reflected in the code.

4. **Budget-conscious defaults.** AIME defaults to 32 train/32 val/30 test with 48 metric calls. APPS defaults to 16/16/16 with 24 metric calls. Both are tunable via CLI flags.

## Running

### Setup

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Create a `.env` file with your OpenAI API key:

```
OPENAI_API_KEY=sk-...
```

For APPS, Docker must be running (the scorer executes code in a sandbox).

### AIME optimization

```bash
.venv/bin/python aime/main.py
```

### APPS optimization

```bash
.venv/bin/python apps/main.py
```

Both scripts accept `--dry-run` for a cheap verification check, and `--help` for all options:

```bash
.venv/bin/python aime/main.py --help
```

## Limitations

- **System-prompt-only optimization.** The bridge assumes the optimization target is a system prompt string, not arbitrary solver logic or tool configuration. Tasks where performance depends primarily on scaffolding or multi-turn strategies will benefit less.
- **Single-sample GEPA evaluations are noisy.** Each `evaluate()` call scores one example at a time. Future work could add mini-batch scoring or repeated evaluations for more stable signal.
- **Validation wins did not reliably transfer.** In the final scaled AIME run, GEPA selected a prompt that improved validation inside the search but lost to the seed prompt on a fresh test recheck. This is the clearest sign that the search signal is still noisy.
- **Serialized Inspect calls.** The threading lock means GEPA's parallelism doesn't speed up the Inspect evaluation phase — only the reflection/proposal phase benefits.
- **Runtime is very high.** The scaled AIME run took on the order of ten hours wall-clock end-to-end in this environment once seed baselines, GEPA search, and the final 30-problem test recheck were included. The main bottleneck is one-example-at-a-time Inspect evaluation combined with serialized `inspect_ai.eval()` calls.
- **APPS feedback is sparse and expensive.** Each APPS evaluation requires a model generation plus Dockerized code execution, and the scorer mostly returns binary pass/fail outcomes. That makes each GEPA call slow and gives the reflection model weak localized debugging signal.
- **APPS proposals remained weak even after fixing scorer-contract drift.** The tightened guidance stopped the earlier `stdin/stdout` and `input_str -> str` drift, but in the final `apps/run_scaled_step5/` search every one of six proposals still lost to the seed on its subsample, so GEPA never accepted a new prompt.
- **APPS runs are not apples-to-apples when split sizes change.** `apps/promptable_apps.py` shuffles once and then slices by requested train/validation/test sizes, so changing those limits changes which problem IDs land in each split unless explicit IDs are pinned.
- **APPS subsampling limits generalization.** The full APPS dataset is much larger than the interview-level slices we could afford to optimize over here, so the reported numbers may not generalize to the broader distribution.
- **Python 3.14 compatibility.** Development used Python 3.14, which triggers Pydantic V1 compatibility warnings. Python 3.11–3.12 is more conservative if issues arise.

## Future Improvements

- **Batch evaluation in the bridge.** Run multiple samples through a single `inspect_ai.eval()` call instead of one-at-a-time, removing the serialization bottleneck.
- **GEPA hyperparameter tuning.** The reflection minibatch size, metric call budget, and candidate selection strategy were set to reasonable defaults but not optimized.
- **Stronger final-prompt selection.** Use repeated held-out rechecks, larger validation sets, or a final selection rule that incorporates stability instead of trusting a single noisy validation aggregate.
- **Pinned APPS splits and stability-aware selection.** Fix explicit APPS problem IDs across runs and integrate repeated rechecks into final prompt selection so same-prompt noise is less likely to masquerade as improvement.
- **Multi-objective optimization.** Optimize for both accuracy and prompt brevity (GEPA supports Pareto fronts natively).
- **Resume support.** GEPA saves state to `run_dir/`; adding `--resume` to the entrypoints would allow continuing interrupted runs.
- **Richer APPS feedback.** Pass failing assertion and test-case details into GEPA side-info so the reflection model can reason about code behavior, not just binary pass/fail.

## AI Usage

AI coding agents were used to help design the repository structure, implement the bridge and task adapters, write tests, and iterate on debugging and environment setup. 

- **Architecture design:** Collaboratively designed the bridge/adapter pattern and `TaskSpec` contract
- **Implementation:** Generated initial implementations of all modules, iteratively refined based on test results and API behavior
- **Debugging:** Diagnosed issues including Inspect's concurrent eval restriction, GEPA's evaluator protocol (keyword arguments, score coercion), and Docker sandbox setup for APPS
- **Documentation:** Drafted this README and the approach document

All code was reviewed and verified through local test runs, dry-run checks, and end-to-end optimization smoke tests before scaling.
