from __future__ import annotations

from dataclasses import dataclass, field
import sys
from types import SimpleNamespace

import common.bridge as bridge
from common.bridge import make_gepa_evaluator
from common.specs import DatasetSplit, TaskSpec


@dataclass
class FakeScore:
    value: float
    explanation: str = ""
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class FakeOutput:
    completion: str


@dataclass
class FakeSampleLog:
    id: str
    input: str
    target: str
    output: FakeOutput
    scores: dict[str, FakeScore]
    error: str | None = None


@dataclass
class FakeEvalLog:
    samples: list[FakeSampleLog]
    error: str | None = None


def test_make_gepa_evaluator_returns_score_and_side_info():
    example = {"id": "ex-1", "question": "What is 2 + 2?"}

    def make_prompted_task(prompt: str) -> dict[str, object]:
        return {"prompt": prompt}

    def set_dataset(task: dict[str, object], dataset: list[object]) -> dict[str, object]:
        task["dataset"] = dataset
        return task

    def run_eval(task: dict[str, object], *, model_name: str) -> list[FakeEvalLog]:
        assert task["prompt"] == "candidate prompt"
        assert task["dataset"] == [example]
        assert model_name == "openai/gpt-4.1-mini"
        return [
            FakeEvalLog(
                samples=[
                    FakeSampleLog(
                        id="sample-1",
                        input="What is 2 + 2?",
                        target="4",
                        output=FakeOutput(completion="ANSWER: 4"),
                        scores={
                            "accuracy": FakeScore(
                                value=1,
                                explanation="exact match",
                                metadata={"judge": "unit-test"},
                            )
                        },
                    )
                ]
            )
        ]

    spec = TaskSpec(
        name="unit-test-task",
        make_base_task=lambda: {"unused": True},
        make_prompted_task=make_prompted_task,
        datasets=DatasetSplit(train=[example]),
        build_feedback=lambda sample_log, sample: {
            "feedback": f"{sample_log.target}::{sample['id']}"
        },
    )

    evaluator = make_gepa_evaluator(
        spec,
        model_name="openai/gpt-4.1-mini",
        inspect_eval_runner=run_eval,
        task_dataset_setter=set_dataset,
    )

    score, side_info = evaluator("candidate prompt", example)

    assert score == 1.0
    assert side_info == {
        "task": "unit-test-task",
        "model": "openai/gpt-4.1-mini",
        "candidate_prompt": "candidate prompt",
        "sample_id": "sample-1",
        "input": "What is 2 + 2?",
        "target": "4",
        "output_text": "ANSWER: 4",
        "score_name": "accuracy",
        "score": 1.0,
        "score_explanation": "exact match",
        "score_metadata": {"judge": "unit-test"},
        "error": None,
        "feedback": "4::ex-1",
    }


def test_make_gepa_evaluator_converts_symbolic_inspect_scores():
    example = {"id": "apps-1"}

    def run_eval(task: dict[str, object], *, model_name: str) -> list[FakeEvalLog]:
        return [
            FakeEvalLog(
                samples=[
                    FakeSampleLog(
                        id="sample-apps-1",
                        input="Solve it",
                        target="target",
                        output=FakeOutput(completion="```python\nprint(1)\n```"),
                        scores={
                            "verify": FakeScore(
                                value="I",
                                explanation="hidden tests failed",
                            )
                        },
                    )
                ]
            )
        ]

    spec = TaskSpec(
        name="apps",
        make_base_task=lambda: {"unused": True},
        make_prompted_task=lambda prompt: {"prompt": prompt},
        datasets=DatasetSplit(validation=[example]),
    )

    evaluator = make_gepa_evaluator(
        spec,
        model_name="openai/gpt-4.1-mini",
        inspect_eval_runner=run_eval,
        task_dataset_setter=lambda task, dataset: task,
    )

    score, side_info = evaluator("candidate prompt", example)

    assert score == 0.0
    assert side_info["score_name"] == "verify"
    assert side_info["score_explanation"] == "hidden tests failed"


def test_make_gepa_evaluator_emits_debug_markers_around_eval():
    example = {"id": "ex-1"}
    messages: list[str] = []

    def run_eval(task: dict[str, object], *, model_name: str) -> list[FakeEvalLog]:
        return [
            FakeEvalLog(
                samples=[
                    FakeSampleLog(
                        id="sample-1",
                        input="prompt",
                        target="4",
                        output=FakeOutput(completion="ANSWER: 4"),
                        scores={"accuracy": FakeScore(value=1)},
                    )
                ]
            )
        ]

    spec = TaskSpec(
        name="unit-test-task",
        make_base_task=lambda: {"unused": True},
        make_prompted_task=lambda prompt: {"prompt": prompt},
        datasets=DatasetSplit(validation=[example]),
    )

    evaluator = make_gepa_evaluator(
        spec,
        model_name="openai/gpt-4.1-mini",
        inspect_eval_runner=run_eval,
        task_dataset_setter=lambda task, dataset: task,
        debug_log=messages.append,
    )

    evaluator("candidate prompt", example)

    assert any("inspect_eval_runner:start" in message for message in messages)
    assert any("inspect_eval_runner:done" in message for message in messages)


def test_make_gepa_evaluator_treats_eval_logs_without_samples_as_failures():
    example = {
        "id": "apps-1",
        "input": "solve it",
        "target": "expected",
    }

    def run_eval(task: dict[str, object], *, model_name: str) -> list[FakeEvalLog]:
        return [FakeEvalLog(samples=[], error="sandbox execution failed")]

    spec = TaskSpec(
        name="apps",
        make_base_task=lambda: {"unused": True},
        make_prompted_task=lambda prompt: {"prompt": prompt},
        datasets=DatasetSplit(test=[example]),
    )

    evaluator = make_gepa_evaluator(
        spec,
        model_name="openai/gpt-4.1-mini",
        inspect_eval_runner=run_eval,
        task_dataset_setter=lambda task, dataset: task,
    )

    score, side_info = evaluator("candidate prompt", example)

    assert score == 0.0
    assert side_info["sample_id"] is None
    assert side_info["input"] == "solve it"
    assert side_info["target"] == "expected"
    assert side_info["output_text"] is None
    assert side_info["score_name"] == "error"
    assert side_info["score_explanation"] == "Inspect evaluation produced no sample logs."
    assert side_info["error"] == "sandbox execution failed"


def test_default_inspect_eval_runner_emits_lock_and_eval_markers(monkeypatch):
    messages: list[str] = []
    calls: list[tuple[object, str, bool, bool, int, int, str]] = []

    def fake_eval(
        task: object,
        *,
        model: str,
        log_samples: bool,
        fail_on_error: bool,
        max_tasks: int,
        max_samples: int,
        display: str,
    ) -> list[str]:
        calls.append((task, model, log_samples, fail_on_error, max_tasks, max_samples, display))
        return ["fake-log"]

    class FakeLock:
        def __enter__(self) -> "FakeLock":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

    monkeypatch.setitem(sys.modules, "inspect_ai", SimpleNamespace(eval=fake_eval))
    monkeypatch.setattr(bridge, "_INSPECT_LOCK", FakeLock())

    logs = bridge._default_inspect_eval_runner(
        {"task": "payload"},
        model_name="openai/gpt-4.1-mini",
        debug_log=messages.append,
    )

    assert logs == ["fake-log"]
    assert calls == [
        (
            {"task": "payload"},
            "openai/gpt-4.1-mini",
            True,
            False,
            1,
            1,
            "none",
        )
    ]
    assert any("inspect_lock:wait" in message for message in messages)
    assert any("inspect_lock:acquired" in message for message in messages)
    assert any("inspect_eval:start" in message for message in messages)
    assert any("inspect_eval:done" in message for message in messages)
