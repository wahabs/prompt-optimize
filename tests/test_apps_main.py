from __future__ import annotations

from pathlib import Path

from apps import main as apps_main


def test_load_repo_env_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=test-key\n", encoding="utf-8")

    loaded = apps_main.load_repo_env(tmp_path)

    assert loaded is True
    assert apps_main.os.environ["OPENAI_API_KEY"] == "test-key"


def test_resolve_artifact_paths_defaults_to_run_local_outputs(tmp_path):
    task_dir = tmp_path / "apps"
    run_dir = task_dir / "run-1"

    paths = apps_main.resolve_artifact_paths(
        task_dir,
        run_dir,
        promote_best_prompt=False,
    )

    assert paths.run_best_prompt_path == run_dir / "best_prompt.txt"
    assert paths.trace_path == run_dir / "main_trace.txt"
    assert paths.recheck_summary_path == run_dir / "fresh_recheck_summary.json"
    assert paths.promoted_best_prompt_path is None


def test_resolve_artifact_paths_supports_explicit_best_prompt_promotion(tmp_path):
    task_dir = tmp_path / "apps"
    run_dir = task_dir / "run-1"

    paths = apps_main.resolve_artifact_paths(
        task_dir,
        run_dir,
        promote_best_prompt=True,
    )

    assert paths.run_best_prompt_path == run_dir / "best_prompt.txt"
    assert paths.promoted_best_prompt_path == task_dir / "best_prompt.txt"


def test_resolve_run_dir_makes_relative_paths_absolute(tmp_path):
    repo_root = tmp_path / "repo"
    task_dir = repo_root / "apps"
    task_dir.mkdir(parents=True)

    run_dir = apps_main.resolve_run_dir(
        task_dir,
        "apps/run-1",
        repo_root=repo_root,
    )

    assert run_dir == (repo_root / "apps/run-1").resolve()
    assert run_dir.is_absolute()


def test_build_recheck_report_serializes_seed_and_best_scores():
    validation_examples = [
        {"metadata": {"problem_id": 2013}},
        {"metadata": {"problem_id": 712}},
    ]
    test_examples = [
        {"metadata": {"problem_id": 594}},
        {"metadata": {"problem_id": 1553}},
    ]

    report = apps_main.build_recheck_report(
        validation_examples=validation_examples,
        test_examples=test_examples,
        seed_validation=0.25,
        seed_test=0.5,
        best_validation=0.75,
        best_test=0.625,
    )

    assert report["validation_problem_ids"] == [2013, 712]
    assert report["test_problem_ids"] == [594, 1553]
    assert report["seed"]["validation_accuracy"] == 0.25
    assert report["seed"]["test_accuracy"] == 0.5
    assert report["best"]["validation_accuracy"] == 0.75
    assert report["best"]["test_accuracy"] == 0.625


def test_build_recheck_report_allows_missing_seed_scores():
    report = apps_main.build_recheck_report(
        validation_examples=[],
        test_examples=[],
        seed_validation=None,
        seed_test=None,
        best_validation=0.25,
        best_test=0.5,
    )

    assert report["validation_problem_ids"] == []
    assert report["test_problem_ids"] == []
    assert report["seed"]["validation_accuracy"] is None
    assert report["seed"]["test_accuracy"] is None
    assert report["best"]["validation_accuracy"] == 0.25
    assert report["best"]["test_accuracy"] == 0.5


def test_apps_search_guidance_states_the_actual_scorer_contract():
    guidance = apps_main.BACKGROUND

    assert "single Python code block" in guidance
    assert "define `solution(...)`" in guidance
    assert "exact Python object type expected by the tests" in guidance
    assert "stdin/stdout" in guidance
    assert "input_str -> str" in guidance
    assert "hidden tests" in guidance
    assert "edge cases" in guidance
    assert "standard-library-only Python" in guidance
