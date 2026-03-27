from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

from common.specs import DatasetSplit, TaskSpec


SEED_PROMPT = """You are a careful competition mathematician.
Solve the problem step by step.
Check your work before giving the final answer.
The last line must be exactly: ANSWER: <integer>
""".strip()

AIME_TRAIN_DATASET = "AI-MO/aimo-validation-aime"
AIME_TEST_DATASET = "MathArena/aime_2025"

AIME_USER_PROMPT_TEMPLATE = """Solve the following AIME problem carefully.

{prompt}

The last line of your response must be exactly:
ANSWER: <integer>
""".strip()

AIME_GENERATE_KWARGS = {
    "temperature": 0.0,
    "seed": 0,
}


def normalize_aime_answer(completion: str) -> str:
    lines = [line.strip() for line in completion.splitlines() if line.strip()]
    candidate = lines[-1] if lines else completion.strip()
    if candidate.upper().startswith("ANSWER:"):
        candidate = candidate.split(":", 1)[1]
    candidate = _strip_boxed(candidate).replace(",", "").strip()
    match = re.search(r"-?\d+", candidate)
    if match:
        return str(int(match.group(0)))
    return candidate


def row_to_example(row: Mapping[str, Any]) -> dict[str, Any]:
    prompt = row.get("problem") or row.get("question") or row.get("prompt") or ""
    answer = row.get("answer") or row.get("target") or ""
    example_id = row.get("id") or row.get("unique_id") or prompt[:32]
    metadata = dict(row.get("metadata") or {})
    if row.get("solution") is not None:
        metadata["solution"] = row["solution"]
    metadata["source_row"] = dict(row)
    return {
        "id": str(example_id),
        "input": str(prompt),
        "target": normalize_aime_answer(str(answer)),
        "metadata": metadata,
    }


def build_aime_dataset_split(
    train_validation_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
    *,
    validation_ratio: float = 0.5,
    seed: int = 0,
) -> DatasetSplit:
    train_validation_examples = [row_to_example(row) for row in train_validation_rows]
    shuffled_examples = list(train_validation_examples)
    random.Random(seed).shuffle(shuffled_examples)

    validation_count = int(len(shuffled_examples) * validation_ratio)
    if validation_ratio > 0 and len(shuffled_examples) > 1 and validation_count == 0:
        validation_count = 1
    train_examples = shuffled_examples[:len(shuffled_examples) - validation_count]
    validation_examples = shuffled_examples[len(shuffled_examples) - validation_count:]
    test_examples = [row_to_example(row) for row in test_rows]

    return DatasetSplit(
        train=train_examples,
        validation=validation_examples,
        test=test_examples,
    )


def load_hf_rows(dataset_name: str, split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_name, split=split)
    return [dict(row) for row in dataset]


def build_aime_solver(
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
        prompt_template_builder(AIME_USER_PROMPT_TEMPLATE),
        generate_builder(**AIME_GENERATE_KWARGS),
    ]


def make_aime_task(system_prompt: str, dataset: Sequence[Any] | None = None):
    from inspect_ai import Task
    from inspect_ai.dataset import Sample
    from inspect_ai.scorer import Score, Target, accuracy, scorer, stderr
    from inspect_ai.solver import TaskState

    @scorer(metrics=[accuracy(), stderr()])
    def aime_scorer():
        async def score(state: TaskState, target: Target) -> Score:
            prediction = normalize_aime_answer(state.output.completion or "")
            expected = normalize_aime_answer(str(target.text))
            return Score(
                value=1 if prediction == expected else 0,
                explanation=f"predicted={prediction!r} expected={expected!r}",
                metadata={"prediction": prediction, "expected": expected},
            )

        return score

    samples = [_coerce_sample(item, sample_type=Sample) for item in dataset or []]
    if not samples:
        samples = [Sample(input="placeholder", target="0")]
    return Task(
        dataset=samples,
        solver=build_aime_solver(system_prompt),
        scorer=aime_scorer(),
        name="aime",
    )


def make_aime_spec(
    *,
    loader=load_hf_rows,
    validation_ratio: float = 0.5,
    seed: int = 0,
) -> TaskSpec:
    """Create the AIME task spec and load its default dataset splits."""

    train_validation_rows = loader(AIME_TRAIN_DATASET, "train")
    test_rows = loader(AIME_TEST_DATASET, "train")
    datasets = build_aime_dataset_split(
        train_validation_rows,
        test_rows,
        validation_ratio=validation_ratio,
        seed=seed,
    )

    return TaskSpec(
        name="aime",
        make_base_task=lambda: make_aime_task(SEED_PROMPT),
        make_prompted_task=make_aime_task,
        datasets=datasets,
        build_feedback=build_aime_feedback,
        coerce_example=example_to_sample,
    )


def build_aime_feedback(sample_log: Any, example: Mapping[str, Any]) -> dict[str, Any]:
    metadata = example.get("metadata", {})
    feedback: dict[str, Any] = {}
    if isinstance(metadata, Mapping) and metadata.get("solution"):
        feedback["reference_solution"] = metadata["solution"]
    return feedback


def example_to_sample(example: Any):
    from inspect_ai.dataset import Sample

    return _coerce_sample(example, sample_type=Sample)


def _coerce_sample(example: Any, *, sample_type: Any):
    if isinstance(example, sample_type):
        return example
    if not isinstance(example, Mapping):
        raise TypeError(f"Unsupported AIME example type: {type(example)!r}")
    return sample_type(
        id=example.get("id"),
        input=example.get("input", ""),
        target=example.get("target", ""),
        metadata=example.get("metadata") or {},
    )


def _strip_boxed(text: str) -> str:
    return re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
