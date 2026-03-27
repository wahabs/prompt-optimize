from __future__ import annotations

from typing import Any, Iterable, Sequence


def limit_examples(examples: Sequence[Any], limit: int | None) -> list[Any]:
    if limit is None:
        return list(examples)
    return list(examples[:limit])


def mean_score(evaluator, prompt: str, examples: Iterable[Any]) -> float:
    scores = [float(evaluator(prompt, example)[0]) for example in examples]
    if not scores:
        return 0.0
    return sum(scores) / len(scores)
