from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from apps.promptable_apps import (
    APPS_PROMPT_TEMPLATE,
    SEED_PROMPT,
    build_apps_dataset_split,
    build_apps_solver,
    make_apps_spec,
    make_prompted_apps_task,
)


def test_build_apps_solver_injects_the_candidate_system_prompt():
    solver = build_apps_solver(
        "custom system prompt",
        system_message_builder=lambda prompt: ("system", prompt),
        prompt_template_builder=lambda template: ("template", template),
        generate_builder=lambda: ("generate", None),
    )

    assert solver == [
        ("system", "custom system prompt"),
        ("template", APPS_PROMPT_TEMPLATE),
        ("generate", None),
    ]


def test_build_apps_dataset_split_is_deterministic_and_bounded():
    samples = [{"id": f"sample-{index}"} for index in range(10)]

    split = build_apps_dataset_split(samples, train_size=4, validation_size=3, test_size=2, seed=11)

    assert len(split.train) == 4
    assert len(split.validation) == 3
    assert len(split.test) == 2
    all_ids = [
        sample["id"]
        for sample in [*split.train, *split.validation, *split.test]
    ]
    assert len(all_ids) == len(set(all_ids))


def test_make_prompted_apps_task_replaces_the_solver():
    captured: dict[str, object] = {}

    def base_task_factory(**kwargs):
        captured["factory_kwargs"] = kwargs
        return {"name": "base-task"}

    def fake_task_with(task, *, solver):
        captured["solver"] = solver
        return {"task": task, "solver": solver}

    task = make_prompted_apps_task(
        "custom system prompt",
        level="competition",
        token_limit=900,
        cache_dir=Path("/tmp/apps-cache"),
        base_task_factory=base_task_factory,
        task_with_fn=fake_task_with,
        system_message_builder=lambda prompt: ("system", prompt),
        prompt_template_builder=lambda template: ("template", template),
        generate_builder=lambda: ("generate", None),
    )

    assert captured["factory_kwargs"] == {
        "level": "competition",
        "token_limit": 900,
        "cache_dir": Path("/tmp/apps-cache"),
    }
    assert captured["solver"] == [
        ("system", "custom system prompt"),
        ("template", APPS_PROMPT_TEMPLATE),
        ("generate", None),
    ]
    assert task["task"] == {"name": "base-task"}


def test_make_apps_spec_uses_the_base_task_dataset_for_split_construction():
    @dataclass
    class FakeTask:
        dataset: list[dict[str, str]]

    def base_task_factory(**kwargs):
        assert kwargs["level"] == "interview"
        assert kwargs["token_limit"] == 1200
        return FakeTask(dataset=[{"id": f"sample-{index}"} for index in range(8)])

    spec = make_apps_spec(
        base_task_factory=base_task_factory,
        cache_dir=Path("/tmp/apps-cache"),
        train_size=3,
        validation_size=2,
        test_size=2,
        token_limit=1200,
        seed=5,
    )

    assert spec.name == "apps"
    assert len(spec.datasets.train) == 3
    assert len(spec.datasets.validation) == 2
    assert len(spec.datasets.test) == 2


def test_seed_prompt_matches_the_apps_execution_contract():
    assert "single Python code block" in SEED_PROMPT
    assert "solution(...)" in SEED_PROMPT
    assert "exact Python object type expected by the tests" in SEED_PROMPT
    assert "stdin/stdout" in SEED_PROMPT
    assert "hidden tests" in SEED_PROMPT
    assert "edge cases" in SEED_PROMPT
    assert "standard library" in SEED_PROMPT
