from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv
load_dotenv(REPO_ROOT / ".env")

from aime.aime_task import AIME_GENERATE_KWARGS, SEED_PROMPT, make_aime_spec
from common.optimization import limit_examples, mean_score
from common.bridge import make_gepa_evaluator
from common.logging_utils import artifact_path, write_text
from common.specs import RunConfig


OBJECTIVE = "Improve the system prompt for solving AIME-style competition math problems."
BACKGROUND = """The prompt is used as the system message for an Inspect AI task.
The model should reason carefully, avoid arithmetic mistakes, and end with a strict
final line formatted as `ANSWER: <integer>`. Use the evaluation feedback to improve
accuracy without making the prompt unnecessarily long.""".strip()


def configure_repo_caches(repo_root: Path) -> None:
    cache_root = repo_root / ".cache" / "huggingface"
    datasets_cache = cache_root / "datasets"
    cache_root.mkdir(parents=True, exist_ok=True)
    datasets_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("HF_DATASETS_CACHE", str(datasets_cache))


configure_repo_caches(REPO_ROOT)


def _progress_log(message: str) -> None:
    print(f"[aime {datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GEPA optimization for the AIME Inspect task.")
    parser.add_argument("--task-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--reflection-model", default="openai/gpt-5")
    parser.add_argument("--train-limit", type=int, default=32)
    parser.add_argument("--validation-limit", type=int, default=32)
    parser.add_argument("--test-limit", type=int, default=30)
    parser.add_argument("--max-metric-calls", type=int, default=48)
    parser.add_argument("--reflection-minibatch-size", type=int, default=3)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--skip-seed-eval",
        action="store_true",
        help="Skip the seed prompt baseline evaluation to save time.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved configuration without starting optimization.",
    )
    return parser.parse_args()


def should_reuse_seed_score(selected_prompt: str, seed_prompt: str, seed_score: float | None) -> bool:
    return seed_score is not None and selected_prompt == seed_prompt


def build_selection_report(
    *,
    result,
    seed_prompt: str,
    seed_validation: float | None,
    seed_test: float | None,
    selected_test: float,
) -> dict[str, object]:
    selected_prompt = result.best_candidate
    if not isinstance(selected_prompt, str):
        raise TypeError(f"Expected a string best candidate, got: {type(selected_prompt)!r}")

    return {
        "selected_candidate_idx": result.best_idx,
        "seed_candidate_idx": 0,
        "selected_prompt_matches_seed": selected_prompt == seed_prompt,
        "seed_validation_accuracy": seed_validation,
        "seed_test_accuracy": seed_test,
        "selected_validation_accuracy": result.val_aggregate_scores[result.best_idx],
        "selected_test_accuracy": selected_test,
    }


def main() -> int:
    args = parse_args()

    config = RunConfig(
        task_model=args.task_model,
        reflection_model=args.reflection_model,
        seed_prompt=SEED_PROMPT,
        train_limit=args.train_limit,
        validation_limit=args.validation_limit,
        test_limit=args.test_limit,
    )

    task_dir = Path(__file__).resolve().parent
    run_dir = Path(args.run_dir) if args.run_dir else task_dir / "run"
    best_prompt_path = artifact_path(task_dir, "best_prompt.txt")

    if args.dry_run:
        print("AIME scaffold is in place.")
        print(f"Best prompt artifact: {best_prompt_path}")
        print(f"Run dir: {run_dir}")
        print(f"Generation config: {AIME_GENERATE_KWARGS}")
        print(config)
        return 0

    from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

    spec = make_aime_spec()
    evaluator = make_gepa_evaluator(
        spec,
        model_name=config.task_model,
        debug_log=_progress_log,
    )

    train_examples = limit_examples(spec.datasets.train, config.train_limit)
    validation_examples = limit_examples(spec.datasets.validation, config.validation_limit)
    test_examples = limit_examples(spec.datasets.test, config.test_limit)

    print(f"Loaded AIME splits: train={len(train_examples)} val={len(validation_examples)} test={len(test_examples)}")
    print(f"Task model: {config.task_model}")
    print(f"Reflection model: {config.reflection_model}")
    print(f"Run dir: {run_dir}")
    print(f"Generation config: {AIME_GENERATE_KWARGS}")

    seed_validation: float | None = None
    seed_test: float | None = None

    if not args.skip_seed_eval:
        seed_validation = mean_score(evaluator, config.seed_prompt, validation_examples)
        seed_test = mean_score(evaluator, config.seed_prompt, test_examples)
        print(f"Seed validation accuracy: {seed_validation:.4f}")
        print(f"Seed test accuracy: {seed_test:.4f}")
    else:
        print("Skipping seed prompt baseline evaluation.")

    _progress_log("optimize_anything:start")
    
    result = optimize_anything(
        seed_candidate=config.seed_prompt,
        evaluator=evaluator,
        dataset=train_examples,
        valset=validation_examples,
        objective=OBJECTIVE,
        background=BACKGROUND,
        config=GEPAConfig(
            engine=EngineConfig(
                max_metric_calls=args.max_metric_calls,
                run_dir=str(run_dir),
                cache_evaluation=True,
                parallel=True,
                max_workers=args.max_workers,
                display_progress_bar=True,
            ),
            reflection=ReflectionConfig(
                reflection_lm=config.reflection_model,
                reflection_minibatch_size=args.reflection_minibatch_size,
            ),
        ),
    )
    _progress_log("optimize_anything:done")

    best_prompt = result.best_candidate
    if not isinstance(best_prompt, str):
        raise TypeError(f"Expected a string best candidate, got: {type(best_prompt)!r}")

    write_text(best_prompt_path, best_prompt.strip() + "\n")
    write_text(run_dir / "result.json", json.dumps(result.to_dict(), indent=2))

    selected_validation = float(result.val_aggregate_scores[result.best_idx])
    if should_reuse_seed_score(best_prompt, config.seed_prompt, seed_test):
        selected_test = seed_test
    else:
        selected_test = mean_score(evaluator, best_prompt, test_examples)

    selection_report = build_selection_report(
        result=result,
        seed_prompt=config.seed_prompt,
        seed_validation=seed_validation,
        seed_test=seed_test,
        selected_test=selected_test,
    )
    write_text(run_dir / "selection_report.json", json.dumps(selection_report, indent=2))

    print(f"Selected candidate index: {result.best_idx}")
    print(f"Selected prompt matches seed: {best_prompt == config.seed_prompt}")
    print(f"Selected validation accuracy (GEPA): {selected_validation:.4f}")
    print(f"Selected test accuracy: {selected_test:.4f}")
    print(f"Saved best prompt to: {best_prompt_path}")
    print(f"Saved result metadata to: {run_dir / 'result.json'}")
    print(f"Saved selection report to: {run_dir / 'selection_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
