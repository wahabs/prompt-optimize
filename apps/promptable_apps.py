from __future__ import annotations

import importlib
import random
from pathlib import Path
from typing import Any, Sequence

from common.specs import DatasetSplit, TaskSpec


SEED_PROMPT = """You are a careful Python programmer solving APPS tasks.
Return only a single Python code block containing the final solution, with no extra text.
Define `solution(...)` using the argument shape implied by the visible tests.
Return the exact Python object type expected by the tests, not a CLI output string, unless the tests themselves expect a string.
Do not default to stdin/stdout programs, `input_str -> str`, or newline-terminated output unless the tests clearly require that contract.
Use only the Python standard library.
Be robust to hidden tests, edge cases, and exact type/format matching.
""".strip()

APPS_PROMPT_TEMPLATE = """
# Now, complete the following task.

## Question:
{question}

## Test Cases:
```python
{test_list_str}
```

## Completion:
""".strip()

APPS_CACHE_DIR = Path(__file__).resolve().parents[1] / ".cache" / "inspect_evals"


def build_apps_solver(
    system_prompt: str,
    *,
    system_message_builder=None,
    prompt_template_builder=None,
    generate_builder=None,
) -> list[Any]:
    if system_message_builder is None or prompt_template_builder is None or generate_builder is None:
        from inspect_ai.solver import generate, prompt_template, system_message

        system_message_builder = system_message_builder or system_message
        prompt_template_builder = prompt_template_builder or prompt_template
        generate_builder = generate_builder or generate

    return [
        system_message_builder(system_prompt),
        prompt_template_builder(APPS_PROMPT_TEMPLATE),
        generate_builder(),
    ]


def build_apps_dataset_split(
    samples: Sequence[Any],
    *,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int = 0,
) -> DatasetSplit:
    shuffled_samples = list(samples)
    random.Random(seed).shuffle(shuffled_samples)

    train = shuffled_samples[:train_size]
    validation = shuffled_samples[train_size : train_size + validation_size]
    test_start = train_size + validation_size
    test = shuffled_samples[test_start : test_start + test_size]
    return DatasetSplit(train=train, validation=validation, test=test)


def make_prompted_apps_task(
    system_prompt: str,
    *,
    level: str = "interview",
    token_limit: int = 1500,
    cache_dir: Path = APPS_CACHE_DIR,
    base_task_factory=None,
    task_with_fn=None,
    system_message_builder=None,
    prompt_template_builder=None,
    generate_builder=None,
):
    if base_task_factory is None:
        base_task_factory = _default_base_task_factory
    if task_with_fn is None:
        from inspect_ai import task_with

        task_with_fn = task_with

    base_task = base_task_factory(
        level=level,
        token_limit=token_limit,
        cache_dir=cache_dir,
    )
    solver = build_apps_solver(
        system_prompt,
        system_message_builder=system_message_builder,
        prompt_template_builder=prompt_template_builder,
        generate_builder=generate_builder,
    )
    return task_with_fn(base_task, solver=solver)


def make_apps_spec(
    *,
    base_task_factory=None,
    cache_dir: Path = APPS_CACHE_DIR,
    level: str = "interview",
    token_limit: int = 1500,
    train_size: int = 16,
    validation_size: int = 16,
    test_size: int = 16,
    seed: int = 0,
) -> TaskSpec:
    """Create the APPS task spec around the stock Inspect Evals implementation."""

    base_task_factory = base_task_factory or _default_base_task_factory
    base_task = base_task_factory(level=level, token_limit=token_limit, cache_dir=cache_dir)
    datasets = build_apps_dataset_split(
        list(base_task.dataset),
        train_size=train_size,
        validation_size=validation_size,
        test_size=test_size,
        seed=seed,
    )

    return TaskSpec(
        name="apps",
        make_base_task=lambda: base_task_factory(
            level=level,
            token_limit=token_limit,
            cache_dir=cache_dir,
        ),
        make_prompted_task=lambda system_prompt: make_prompted_apps_task(
            system_prompt,
            level=level,
            token_limit=token_limit,
            cache_dir=cache_dir,
            base_task_factory=base_task_factory,
        ),
        datasets=datasets,
        build_feedback=build_apps_feedback,
    )


def build_apps_feedback(sample_log: Any, example: Any) -> dict[str, Any]:
    metadata = getattr(example, "metadata", None)
    if not isinstance(metadata, dict):
        return {}

    feedback: dict[str, Any] = {}
    if "problem_id" in metadata:
        feedback["problem_id"] = metadata["problem_id"]
    if "difficulty" in metadata:
        feedback["difficulty"] = metadata["difficulty"]
    return feedback


def _default_base_task_factory(*, level: str, token_limit: int, cache_dir: Path):
    cache_dir.mkdir(parents=True, exist_ok=True)

    apps_module = importlib.import_module("inspect_evals.apps.apps")
    apps_module.INSPECT_EVALS_CACHE_PATH = cache_dir
    return apps_module.apps(
        temperature=0.0,
        num_epochs=1,
        level=level,
        token_limit=token_limit,
    )
