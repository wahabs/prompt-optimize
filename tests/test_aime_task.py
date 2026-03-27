from __future__ import annotations

from aime.aime_task import (
    AIME_GENERATE_KWARGS,
    AIME_TEST_DATASET,
    AIME_TRAIN_DATASET,
    build_aime_dataset_split,
    build_aime_solver,
    make_aime_spec,
    normalize_aime_answer,
    row_to_example,
)


def test_normalize_aime_answer_extracts_integer_from_final_line():
    completion = """We compute carefully.
Therefore the value is \\boxed{042}.
ANSWER: \\boxed{042}
"""

    assert normalize_aime_answer(completion) == "42"


def test_row_to_example_preserves_prompt_target_and_solution_metadata():
    row = {
        "id": "aime-1",
        "problem": "Find x if x + 2 = 4.",
        "answer": "2",
        "solution": "Subtract 2 from both sides.",
    }

    example = row_to_example(row)

    assert example["id"] == "aime-1"
    assert example["input"] == "Find x if x + 2 = 4."
    assert example["target"] == "2"
    assert example["metadata"]["solution"] == "Subtract 2 from both sides."


def test_build_aime_dataset_split_creates_deterministic_train_validation_and_test_sets():
    train_validation_rows = [
        {"id": f"train-{index}", "problem": f"Problem {index}", "answer": str(index)}
        for index in range(6)
    ]
    test_rows = [
        {"id": f"test-{index}", "problem": f"Test {index}", "answer": str(index)}
        for index in range(2)
    ]

    split = build_aime_dataset_split(train_validation_rows, test_rows, validation_ratio=0.5, seed=7)

    assert len(split.train) == 3
    assert len(split.validation) == 3
    assert len(split.test) == 2
    assert {sample["id"] for sample in split.train}.isdisjoint(
        {sample["id"] for sample in split.validation}
    )


def test_build_aime_solver_pins_deterministic_generation_settings():
    generate_calls: list[dict[str, object]] = []

    solver = build_aime_solver(
        "custom system prompt",
        system_message_builder=lambda prompt: ("system", prompt),
        prompt_template_builder=lambda template: ("template", template),
        generate_builder=lambda **kwargs: generate_calls.append(kwargs) or ("generate", kwargs),
    )

    assert solver == [
        ("system", "custom system prompt"),
        ("template", "Solve the following AIME problem carefully.\n\n{prompt}\n\nThe last line of your response must be exactly:\nANSWER: <integer>"),
        ("generate", AIME_GENERATE_KWARGS),
    ]
    assert generate_calls == [AIME_GENERATE_KWARGS]


def test_make_aime_spec_uses_loader_for_expected_datasets():
    def loader(dataset_name: str, split: str) -> list[dict[str, str]]:
        if dataset_name == AIME_TRAIN_DATASET:
            return [
                {"id": "tv-1", "problem": "Problem 1", "answer": "1"},
                {"id": "tv-2", "problem": "Problem 2", "answer": "2"},
            ]
        if dataset_name == AIME_TEST_DATASET:
            return [{"id": "test-1", "problem": "Problem 3", "answer": "3"}]
        raise AssertionError(f"Unexpected dataset: {dataset_name} / {split}")

    spec = make_aime_spec(loader=loader, validation_ratio=0.5, seed=1)

    assert spec.name == "aime"
    assert len(spec.datasets.train) == 1
    assert len(spec.datasets.validation) == 1
    assert len(spec.datasets.test) == 1
