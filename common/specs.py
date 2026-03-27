from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence


Example = Any
TaskFactory = Callable[[], Any]
PromptedTaskFactory = Callable[[str], Any]
FeedbackBuilder = Callable[[Any, Example], Mapping[str, Any]]
ExampleConverter = Callable[[Example], Any]


@dataclass(slots=True)
class DatasetSplit:
    """Lightweight container for train/validation/test examples."""

    train: Sequence[Example] = field(default_factory=list)
    validation: Sequence[Example] = field(default_factory=list)
    test: Sequence[Example] = field(default_factory=list)

    def all_examples(self) -> Iterable[Example]:
        yield from self.train
        yield from self.validation
        yield from self.test


@dataclass(slots=True)
class TaskSpec:
    """Describes how a prompt-optimizable Inspect task should be built."""

    name: str
    make_base_task: TaskFactory
    make_prompted_task: PromptedTaskFactory
    datasets: DatasetSplit
    build_feedback: FeedbackBuilder | None = None
    coerce_example: ExampleConverter | None = None


@dataclass(slots=True)
class RunConfig:
    """Common optimization configuration shared by task-local scripts."""

    task_model: str
    reflection_model: str
    seed_prompt: str
    train_limit: int | None = None
    validation_limit: int | None = None
    test_limit: int | None = None
