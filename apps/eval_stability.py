from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from apps.promptable_apps import SEED_PROMPT, make_apps_spec
from common.bridge import make_gepa_evaluator


DEFAULT_TASK_MODEL = "openai/gpt-4.1-mini"
REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProbePaths:
    rows_path: Path
    summary_path: Path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Repeatedly re-evaluate APPS examples and archive stability evidence.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--task-model", default=DEFAULT_TASK_MODEL)
    parser.add_argument("--train-limit", type=int, default=4)
    parser.add_argument("--validation-limit", type=int, default=4)
    parser.add_argument("--test-limit", type=int, default=8)
    parser.add_argument("--problem-id", action="append", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rows-path")
    parser.add_argument("--summary-path")
    prompt_group = parser.add_mutually_exclusive_group(required=True)
    prompt_group.add_argument("--seed", action="store_true")
    prompt_group.add_argument("--prompt-path")
    prompt_group.add_argument("--candidate-path")
    parser.add_argument("--candidate-idx", type=int)

    args = parser.parse_args(argv)
    if args.candidate_path and args.candidate_idx is None:
        parser.error("--candidate-idx is required when --candidate-path is used.")
    if not args.candidate_path and args.candidate_idx is not None:
        parser.error("--candidate-idx can only be used with --candidate-path.")
    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")
    return args


def load_candidate_text(candidates_path: Path, candidate_idx: int) -> str:
    payload = json.loads(candidates_path.read_text(encoding="utf-8"))
    candidate = payload[candidate_idx]
    return candidate["current_candidate"]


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


def select_examples_by_problem_id(examples: list[Any], problem_ids: set[int]) -> list[Any]:
    selected: list[Any] = []
    for example in examples:
        metadata = getattr(example, "metadata", None)
        if isinstance(metadata, dict) and metadata.get("problem_id") in problem_ids:
            selected.append(example)
    return selected


def output_hash(output_text: str | None) -> str:
    normalized = output_text if output_text is not None else "<none>"
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]


def resolve_probe_paths(
    run_dir: Path,
    *,
    rows_path: Path | None = None,
    summary_path: Path | None = None,
) -> ProbePaths:
    return ProbePaths(
        rows_path=rows_path or run_dir / "stability_probe_rows.jsonl",
        summary_path=summary_path or run_dir / "stability_probe_summary.json",
    )


def resolve_prompt_text(args: argparse.Namespace, *, seed_prompt: str = SEED_PROMPT) -> str:
    if args.seed:
        return seed_prompt
    if args.prompt_path:
        return Path(args.prompt_path).read_text(encoding="utf-8")
    if args.candidate_path:
        return load_candidate_text(Path(args.candidate_path), args.candidate_idx)
    raise ValueError("No prompt source was selected.")


def summarize_probe_rows(rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {}

    for row in rows:
        problem_id = int(row["problem_id"])
        summary = grouped.setdefault(
            problem_id,
            {
                "scores": [],
                "unique_output_hashes": [],
            },
        )
        summary["scores"].append(float(row["score"]))
        output_hash_value = row["output_hash"]
        if output_hash_value not in summary["unique_output_hashes"]:
            summary["unique_output_hashes"].append(output_hash_value)

    for summary in grouped.values():
        scores = summary["scores"]
        summary["mean_score"] = sum(scores) / len(scores)
        summary["stable_score"] = len(set(scores)) == 1
        summary["stable_output"] = len(summary["unique_output_hashes"]) == 1

    return grouped


def build_probe_rows(
    prompt_text: str,
    examples: list[Any],
    *,
    repeats: int,
    evaluator,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    for rep in range(repeats):
        for example in examples:
            score, side_info = evaluator(prompt_text, example)
            output_text = side_info.get("output_text")
            rows.append(
                {
                    "rep": rep,
                    "problem_id": int(_problem_id_for_example(example, side_info)),
                    "score": float(score),
                    "score_name": side_info.get("score_name"),
                    "output_hash": output_hash(output_text),
                    "output_len": len(output_text) if isinstance(output_text, str) else 0,
                    "error": _normalize_error(side_info.get("error")),
                }
            )

    return rows


def main(argv: Sequence[str] | None = None) -> int:
    load_repo_env(REPO_ROOT)
    args = parse_args(argv)
    run_dir = Path(args.run_dir)
    paths = resolve_probe_paths(
        run_dir,
        rows_path=Path(args.rows_path) if args.rows_path else None,
        summary_path=Path(args.summary_path) if args.summary_path else None,
    )
    prompt_text = resolve_prompt_text(args)

    spec = make_apps_spec(
        train_size=args.train_limit,
        validation_size=args.validation_limit,
        test_size=args.test_limit,
    )
    requested_problem_ids = set(args.problem_id)
    examples = select_examples_by_problem_id(list(spec.datasets.all_examples()), requested_problem_ids)
    found_problem_ids = {
        int(getattr(example, "metadata", {}).get("problem_id"))
        for example in examples
        if isinstance(getattr(example, "metadata", None), dict)
    }
    missing_problem_ids = sorted(requested_problem_ids - found_problem_ids)
    if missing_problem_ids:
        raise ValueError(f"Could not find APPS examples for problem ids: {missing_problem_ids}")

    evaluator = make_gepa_evaluator(spec, model_name=args.task_model)
    rows = build_probe_rows(
        prompt_text,
        examples,
        repeats=args.repeats,
        evaluator=evaluator,
    )
    summary = summarize_probe_rows(rows)
    summary_payload = {
        "run_dir": str(run_dir),
        "task_model": args.task_model,
        "problem_ids": [int(problem_id) for problem_id in args.problem_id],
        "repeats": args.repeats,
        "prompt_source": _prompt_source_label(args),
        "summary": summary,
    }

    paths.rows_path.parent.mkdir(parents=True, exist_ok=True)
    paths.rows_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    paths.summary_path.parent.mkdir(parents=True, exist_ok=True)
    paths.summary_path.write_text(json.dumps(summary_payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"Wrote {len(rows)} probe rows to {paths.rows_path}")
    print(f"Wrote summary report to {paths.summary_path}")
    for problem_id, problem_summary in summary.items():
        print(
            f"problem_id={problem_id} scores={problem_summary['scores']} "
            f"stable_score={problem_summary['stable_score']} "
            f"stable_output={problem_summary['stable_output']}"
        )
    return 0


def _normalize_error(error: Any) -> str | None:
    if error is None:
        return None
    if isinstance(error, str):
        return error
    return str(error)


def _problem_id_for_example(example: Any, side_info: dict[str, Any]) -> int:
    if "problem_id" in side_info and side_info["problem_id"] is not None:
        return int(side_info["problem_id"])

    metadata = getattr(example, "metadata", None)
    if isinstance(metadata, dict) and metadata.get("problem_id") is not None:
        return int(metadata["problem_id"])
    raise ValueError("APPS example is missing problem_id metadata.")


def _prompt_source_label(args: argparse.Namespace) -> str:
    if args.seed:
        return "seed"
    if args.prompt_path:
        return "prompt_path"
    if args.candidate_path:
        return "candidate_path"
    return "unknown"


if __name__ == "__main__":
    raise SystemExit(main())
