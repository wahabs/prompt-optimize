from __future__ import annotations

from datetime import datetime
import threading
from typing import Any, Callable, Mapping

from common.specs import TaskSpec

# Inspect AI does not support concurrent eval_async calls, so we serialize
# all Inspect evaluations even when GEPA dispatches them from parallel threads.
_INSPECT_LOCK = threading.Lock()


def make_gepa_evaluator(
    spec: TaskSpec,
    model_name: str,
    *,
    inspect_eval_runner: Callable[[Any], list[Any]] | None = None,
    task_dataset_setter: Callable[[Any, list[Any]], Any] | None = None,
    debug_log: Callable[[str], None] | None = None,
) -> Callable[[str, Any], tuple[float, dict[str, Any]]]:
    """Return a GEPA-compatible evaluator for one Inspect task spec.

    The evaluator is dependency-injectable so unit tests can exercise the logic
    without a full Inspect runtime.
    """

    inspect_eval_runner = inspect_eval_runner or (
        lambda task, *, model_name: _default_inspect_eval_runner(
            task,
            model_name=model_name,
            debug_log=debug_log,
        )
    )

    task_dataset_setter = task_dataset_setter or _default_task_dataset_setter

    def evaluate(candidate_prompt: str, example: Any) -> tuple[float, dict[str, Any]]:
        dataset_example = spec.coerce_example(example) if spec.coerce_example else example
        task = spec.make_prompted_task(candidate_prompt)
        task = task_dataset_setter(task, [dataset_example])

        _emit_debug_log(
            debug_log,
            "inspect_eval_runner:start",
            task=spec.name,
            sample_id=_sample_identifier(dataset_example),
        )

        logs = inspect_eval_runner(task, model_name=model_name)

        _emit_debug_log(
            debug_log,
            "inspect_eval_runner:done",
            task=spec.name,
            sample_id=_sample_identifier(dataset_example),
            logs=len(logs),
        )
        if not logs:
            raise ValueError(f"Inspect evaluation produced no logs for task '{spec.name}'.")

        eval_log = logs[0]
        samples = getattr(eval_log, "samples", None) or []

        if not samples:
            return 0.0, {
                "task": spec.name,
                "model": model_name,
                "candidate_prompt": candidate_prompt,
                "sample_id": None,
                "input": _example_field(example, "input"),
                "target": _example_field(example, "target"),
                "output_text": None,
                "score_name": "error",
                "score": 0.0,
                "score_explanation": "Inspect evaluation produced no sample logs.",
                "score_metadata": None,
                "error": getattr(eval_log, "error", None),
            }

        sample_log = samples[0]
        score_name, score = _first_score(sample_log)
        numeric_score = _coerce_score(score.value)

        side_info = {
            "task": spec.name,
            "model": model_name,
            "candidate_prompt": candidate_prompt,
            "sample_id": getattr(sample_log, "id", None),
            "input": getattr(sample_log, "input", None),
            "target": getattr(sample_log, "target", None),
            "output_text": _extract_output_text(getattr(sample_log, "output", None)),
            "score_name": score_name,
            "score": numeric_score,
            "score_explanation": getattr(score, "explanation", None),
            "score_metadata": getattr(score, "metadata", None),
            "error": getattr(sample_log, "error", None),
        }

        if spec.build_feedback:
            side_info.update(spec.build_feedback(sample_log, example))

        return numeric_score, side_info

    return evaluate


def _default_task_dataset_setter(task: Any, dataset: list[Any]) -> Any:
    from inspect_ai import task_with

    return task_with(task, dataset=dataset)


def _default_inspect_eval_runner(
    task: Any,
    *,
    model_name: str,
    debug_log: Callable[[str], None] | None = None,
) -> list[Any]:
    from inspect_ai import eval as inspect_eval

    # Slow single-sample Inspect calls can look hung unless we mark the boundary.
    _emit_debug_log(debug_log, "inspect_lock:wait", model=model_name)

    with _INSPECT_LOCK:
        _emit_debug_log(debug_log, "inspect_lock:acquired", model=model_name)
        _emit_debug_log(debug_log, "inspect_eval:start", model=model_name)
        logs = inspect_eval(
            task,
            model=model_name,
            log_samples=True,
            fail_on_error=False,
            max_tasks=1,
            max_samples=1,
            display="none",
        )
        _emit_debug_log(debug_log, "inspect_eval:done", model=model_name, logs=len(logs))
        return logs


def _first_sample(eval_log: Any) -> Any:
    samples = getattr(eval_log, "samples", None) or []
    if not samples:
        raise ValueError("Inspect evaluation log does not contain any sample logs.")
    return samples[0]


def _first_score(sample_log: Any) -> tuple[str, Any]:
    scores = getattr(sample_log, "scores", None)
    if not isinstance(scores, Mapping) or not scores:
        raise ValueError("Inspect sample log does not contain any scores.")
    return next(iter(scores.items()))


def _coerce_score(value: Any) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        pass

    try:
        from inspect_ai.scorer import value_to_float

        return value_to_float()(value)
    except Exception:
        symbolic_scores = {
            "c": 1.0,
            "p": 0.5,
            "i": 0.0,
            "n": 0.0,
            "true": 1.0,
            "false": 0.0,
            "yes": 1.0,
            "no": 0.0,
        }
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in symbolic_scores:
                return symbolic_scores[normalized]
        raise


def _extract_output_text(output: Any) -> Any:
    if output is None:
        return None
    if isinstance(output, str):
        return output
    for attribute in ("completion", "text"):
        value = getattr(output, attribute, None)
        if value is not None:
            return value
    return str(output)


def _emit_debug_log(debug_log: Callable[[str], None] | None, event: str, **fields: Any) -> None:
    if debug_log is None:
        return

    parts = [f"[bridge {datetime.now().isoformat(timespec='seconds')}]", event]
    for key, value in fields.items():
        parts.append(f"{key}={value}")
    debug_log(" ".join(parts))


def _sample_identifier(example: Any) -> Any:
    if isinstance(example, Mapping):
        for key in ("id", "sample_id"):
            if key in example:
                return example[key]
        metadata = example.get("metadata")
        if isinstance(metadata, Mapping) and "problem_id" in metadata:
            return metadata["problem_id"]

    metadata = getattr(example, "metadata", None)
    if isinstance(metadata, Mapping) and "problem_id" in metadata:
        return metadata["problem_id"]

    return getattr(example, "id", None)


def _example_field(example: Any, field: str) -> Any:
    if isinstance(example, Mapping):
        return example.get(field)
    return getattr(example, field, None)
