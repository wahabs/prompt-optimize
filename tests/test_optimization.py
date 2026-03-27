from __future__ import annotations

from common.optimization import limit_examples, mean_score


def test_limit_examples_respects_none_and_requested_size():
    examples = [1, 2, 3, 4]

    assert limit_examples(examples, None) == [1, 2, 3, 4]
    assert limit_examples(examples, 2) == [1, 2]


def test_mean_score_averages_scores_from_the_evaluator():
    calls: list[tuple[str, int]] = []

    def evaluator(prompt: str, example: int):
        calls.append((prompt, example))
        return float(example), {"example": example}

    score = mean_score(evaluator, "candidate prompt", [1, 2, 5])

    assert score == 8 / 3
    assert calls == [
        ("candidate prompt", 1),
        ("candidate prompt", 2),
        ("candidate prompt", 5),
    ]
