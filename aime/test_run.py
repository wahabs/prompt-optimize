"""Quick single-sample verification of the AIME Inspect task."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

from inspect_ai import eval as inspect_eval, task_with

from aime.aime_task import SEED_PROMPT, make_aime_spec


def main() -> int:
    spec = make_aime_spec()
    sample_dict = spec.datasets.train[0]
    sample = spec.coerce_example(sample_dict)

    print(f"Problem (first 200 chars): {sample.input[:200]}...")
    print(f"Target: {sample.target}")
    print(f"Seed prompt: {SEED_PROMPT}\n")

    task = spec.make_prompted_task(SEED_PROMPT)
    task = task_with(task, dataset=[sample])

    logs = inspect_eval(
        task,
        model="openai/gpt-4.1-mini",
        log_samples=True,
        fail_on_error=False,
        max_tasks=1,
        max_samples=1,
    )

    log = logs[0]
    sample_log = log.samples[0]
    score_name, score_obj = next(iter(sample_log.scores.items()))

    print(f"\n--- Model output ---")
    output_text = sample_log.output.completion if sample_log.output else "(none)"
    print(output_text)
    print(f"\n--- Scoring ---")
    print(f"Score: {score_obj.value}")
    print(f"Explanation: {score_obj.explanation}")
    if sample_log.error:
        print(f"Error: {sample_log.error}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
