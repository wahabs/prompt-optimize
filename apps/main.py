from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from apps.promptable_apps import SEED_PROMPT, make_apps_spec
from common.optimization import limit_examples, mean_score
from common.bridge import make_gepa_evaluator
from common.logging_utils import artifact_path, tee_output, write_text
from common.specs import RunConfig


OBJECTIVE = "Improve the system prompt for solving APPS Python programming tasks."
BACKGROUND = """The prompt is used as the system message for the Inspect Evals APPS task.
The scorer extracts a single Python code block from the response and executes tests such as
`assert solution(test_input) == expected_output`, so proposals must preserve that contract.
Return only a single Python code block.
define `solution(...)` for the test inputs shown in the prompt.
Return the exact Python object type expected by the tests, not a CLI output string.
Do not steer the model toward stdin/stdout programs, a mandatory `input_str -> str`
signature, or newline-terminated string output unless the scorer or visible tests require it.
Prefer changes that improve correctness on hidden tests, edge cases, exact type/format
matching, and standard-library-only Python without bloating the prompt.""".strip()


@dataclass(frozen=True)
class ArtifactPaths:
    run_best_prompt_path: Path
    trace_path: Path
    recheck_summary_path: Path
    promoted_best_prompt_path: Path | None


def load_repo_env(repo_root: Path) -> bool:
    env_path = repo_root / ".env"
    if not env_path.exists():
        return False

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)
    return bool(os.environ.get("OPENAI_API_KEY"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run GEPA optimization for the APPS Inspect task.")
    parser.add_argument("--task-model", default="openai/gpt-4.1-mini")
    parser.add_argument("--reflection-model", default="openai/gpt-5")
    parser.add_argument("--train-limit", type=int, default=16)
    parser.add_argument("--validation-limit", type=int, default=16)
    parser.add_argument("--test-limit", type=int, default=16)
    parser.add_argument("--max-metric-calls", type=int, default=24)
    parser.add_argument("--reflection-minibatch-size", type=int, default=2)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--skip-seed-eval",
        action="store_true",
        help="Skip the seed prompt baseline evaluation to save time.",
    )
    parser.add_argument(
        "--promote-best-prompt",
        action="store_true",
        help="Also copy the run's best prompt to apps/best_prompt.txt after the fresh re-check completes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved configuration without starting optimization.",
    )
    return parser.parse_args()


def resolve_run_dir(task_dir: Path, run_dir_arg: str | None, *, repo_root: Path = REPO_ROOT) -> Path:
    run_dir = Path(run_dir_arg) if run_dir_arg else task_dir / "run"
    if not run_dir.is_absolute():
        run_dir = repo_root / run_dir
    return run_dir.resolve()


def resolve_artifact_paths(task_dir: Path, run_dir: Path, *, promote_best_prompt: bool) -> ArtifactPaths:
    return ArtifactPaths(
        run_best_prompt_path=run_dir / "best_prompt.txt",
        trace_path=run_dir / "main_trace.txt",
        recheck_summary_path=run_dir / "fresh_recheck_summary.json",
        promoted_best_prompt_path=artifact_path(task_dir, "best_prompt.txt") if promote_best_prompt else None,
    )


def build_recheck_report(
    *,
    validation_examples,
    test_examples,
    seed_validation: float | None,
    seed_test: float | None,
    best_validation: float,
    best_test: float,
) -> dict[str, object]:
    return {
        "validation_problem_ids": _problem_ids_for_examples(validation_examples),
        "test_problem_ids": _problem_ids_for_examples(test_examples),
        "seed": {
            "validation_accuracy": seed_validation,
            "test_accuracy": seed_test,
        },
        "best": {
            "validation_accuracy": best_validation,
            "test_accuracy": best_test,
        },
    }


def main() -> int:
    load_repo_env(REPO_ROOT)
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
    run_dir = resolve_run_dir(task_dir, args.run_dir)
    artifact_paths = resolve_artifact_paths(
        task_dir,
        run_dir,
        promote_best_prompt=args.promote_best_prompt,
    )

    if args.dry_run:
        print("APPS scaffold is in place.")
        print(f"Run best prompt artifact: {artifact_paths.run_best_prompt_path}")
        if artifact_paths.promoted_best_prompt_path is not None:
            print(f"Promoted best prompt artifact: {artifact_paths.promoted_best_prompt_path}")
        print(f"Run trace: {artifact_paths.trace_path}")
        print(f"Fresh recheck summary: {artifact_paths.recheck_summary_path}")
        print(f"Run dir: {run_dir}")
        print(config)
        return 0

    from gepa.optimize_anything import EngineConfig, GEPAConfig, ReflectionConfig, optimize_anything

    with tee_output(artifact_paths.trace_path):
        spec = make_apps_spec(
            train_size=config.train_limit or 16,
            validation_size=config.validation_limit or 16,
            test_size=config.test_limit or 16,
        )
        evaluator = make_gepa_evaluator(spec, model_name=config.task_model)

        train_examples = limit_examples(spec.datasets.train, config.train_limit)
        validation_examples = limit_examples(spec.datasets.validation, config.validation_limit)
        test_examples = limit_examples(spec.datasets.test, config.test_limit)

        print(f"Loaded APPS splits: train={len(train_examples)} val={len(validation_examples)} test={len(test_examples)}")
        print(f"Task model: {config.task_model}")
        print(f"Reflection model: {config.reflection_model}")
        print(f"Run dir: {run_dir}")

        seed_validation: float | None = None
        seed_test: float | None = None
        if not args.skip_seed_eval:
            seed_validation = mean_score(evaluator, config.seed_prompt, validation_examples)
            seed_test = mean_score(evaluator, config.seed_prompt, test_examples)
            print(f"Seed validation accuracy: {seed_validation:.4f}")
            print(f"Seed test accuracy: {seed_test:.4f}")
        else:
            print("Skipping seed prompt baseline evaluation.")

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

        best_prompt = result.best_candidate
        if not isinstance(best_prompt, str):
            raise TypeError(f"Expected a string best candidate, got: {type(best_prompt)!r}")

        write_text(artifact_paths.run_best_prompt_path, best_prompt.strip() + "\n")
        write_text(run_dir / "result.json", json.dumps(result.to_dict(), indent=2))

        best_validation = mean_score(evaluator, best_prompt, validation_examples)
        best_test = mean_score(evaluator, best_prompt, test_examples)
        recheck_report = build_recheck_report(
            validation_examples=validation_examples,
            test_examples=test_examples,
            seed_validation=seed_validation,
            seed_test=seed_test,
            best_validation=best_validation,
            best_test=best_test,
        )
        write_text(artifact_paths.recheck_summary_path, json.dumps(recheck_report, indent=2))
        if artifact_paths.promoted_best_prompt_path is not None:
            write_text(artifact_paths.promoted_best_prompt_path, best_prompt.strip() + "\n")
        print(f"Best validation accuracy: {best_validation:.4f}")
        print(f"Best test accuracy: {best_test:.4f}")
        print(f"Saved run best prompt to: {artifact_paths.run_best_prompt_path}")
        print(f"Saved fresh recheck summary to: {artifact_paths.recheck_summary_path}")
        if artifact_paths.promoted_best_prompt_path is not None:
            print(f"Promoted best prompt to: {artifact_paths.promoted_best_prompt_path}")
        print(f"Saved result metadata to: {run_dir / 'result.json'}")
    return 0


def _problem_ids_for_examples(examples) -> list[int]:
    problem_ids: list[int] = []
    for example in examples:
        metadata = _metadata_for_example(example)
        problem_id = metadata.get("problem_id")
        if problem_id is not None:
            problem_ids.append(int(problem_id))
    return problem_ids


def _metadata_for_example(example) -> dict[str, object]:
    if isinstance(example, dict):
        metadata = example.get("metadata")
    else:
        metadata = getattr(example, "metadata", None)
    if isinstance(metadata, dict):
        return metadata
    return {}


if __name__ == "__main__":
    raise SystemExit(main())
