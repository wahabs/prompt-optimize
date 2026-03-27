from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from aime import main as aime_main


@dataclass
class FakeResult:
    best_idx: int
    best_candidate: str
    val_aggregate_scores: list[float]
    seed: int | None = 0


def test_should_reuse_seed_score_only_when_selected_prompt_is_seed():
    seed_prompt = "seed prompt"

    assert aime_main.should_reuse_seed_score(seed_prompt, seed_prompt, 0.5) is True
    assert aime_main.should_reuse_seed_score("best prompt", seed_prompt, 0.5) is False
    assert aime_main.should_reuse_seed_score(seed_prompt, seed_prompt, None) is False


def test_build_selection_report_uses_gepa_validation_score_for_selected_candidate():
    result = FakeResult(
        best_idx=1,
        best_candidate="best prompt",
        val_aggregate_scores=[0.25, 0.75],
        seed=0,
    )

    report = aime_main.build_selection_report(
        result=result,
        seed_prompt="seed prompt",
        seed_validation=0.25,
        seed_test=0.5,
        selected_test=0.625,
    )

    assert report == {
        "selected_candidate_idx": 1,
        "seed_candidate_idx": 0,
        "selected_prompt_matches_seed": False,
        "seed_validation_accuracy": 0.25,
        "seed_test_accuracy": 0.5,
        "selected_validation_accuracy": 0.75,
        "selected_test_accuracy": 0.625,
    }


def test_configure_repo_caches_defaults_hf_cache_dirs_to_repo_local_paths(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_DATASETS_CACHE", raising=False)

    aime_main.configure_repo_caches(tmp_path)

    assert aime_main.os.environ["HF_HOME"] == str(tmp_path / ".cache" / "huggingface")
    assert aime_main.os.environ["HF_DATASETS_CACHE"] == str(tmp_path / ".cache" / "huggingface" / "datasets")
