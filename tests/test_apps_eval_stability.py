from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from apps.eval_stability import (
    load_candidate_text,
    load_repo_env,
    output_hash,
    parse_args,
    resolve_probe_paths,
    resolve_prompt_text,
    select_examples_by_problem_id,
    summarize_probe_rows,
)
from apps.promptable_apps import SEED_PROMPT


def test_load_repo_env_reads_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=test-key\n", encoding="utf-8")

    loaded = load_repo_env(tmp_path)

    assert loaded is True
    assert load_repo_env.__globals__["os"].environ["OPENAI_API_KEY"] == "test-key"


def test_select_examples_by_problem_id_preserves_input_order():
    examples = [
        SimpleNamespace(metadata={"problem_id": 2013}),
        SimpleNamespace(metadata={"problem_id": 712}),
        SimpleNamespace(metadata={"problem_id": 1871}),
        SimpleNamespace(metadata={"problem_id": 561}),
    ]

    selected = select_examples_by_problem_id(examples, {561, 712})

    assert [example.metadata["problem_id"] for example in selected] == [712, 561]


def test_output_hash_is_deterministic_and_distinguishes_none():
    first = output_hash("print('hello')\n")
    second = output_hash("print('hello')\n")
    missing = output_hash(None)

    assert first == second
    assert len(first) == 12
    assert first != missing


def test_summarize_probe_rows_groups_by_problem_id():
    rows = [
        {"problem_id": 712, "score": 0.0, "output_hash": "aaa"},
        {"problem_id": 712, "score": 1.0, "output_hash": "bbb"},
        {"problem_id": 1871, "score": 0.0, "output_hash": "ccc"},
        {"problem_id": 1871, "score": 0.0, "output_hash": "ccc"},
    ]

    summary = summarize_probe_rows(rows)

    assert summary[712]["scores"] == [0.0, 1.0]
    assert summary[712]["mean_score"] == 0.5
    assert summary[712]["unique_output_hashes"] == ["aaa", "bbb"]
    assert summary[712]["stable_score"] is False
    assert summary[712]["stable_output"] is False

    assert summary[1871]["scores"] == [0.0, 0.0]
    assert summary[1871]["mean_score"] == 0.0
    assert summary[1871]["unique_output_hashes"] == ["ccc"]
    assert summary[1871]["stable_score"] is True
    assert summary[1871]["stable_output"] is True


def test_load_candidate_text_reads_candidate_from_run_artifact(tmp_path):
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(
        json.dumps(
            [
                {"current_candidate": "seed"},
                {"current_candidate": "You are an expert competitive-programming Python developer."},
            ]
        ),
        encoding="utf-8",
    )

    candidate_text = load_candidate_text(candidates_path, 1)

    assert "expert competitive-programming Python developer" in candidate_text


def test_parse_args_supports_multiple_problem_ids():
    args = parse_args(
        [
            "--run-dir",
            "/tmp/run",
            "--candidate-path",
            "/tmp/candidates.json",
            "--candidate-idx",
            "1",
            "--problem-id",
            "712",
            "--problem-id",
            "1871",
            "--repeats",
            "3",
        ]
    )

    assert args.problem_id == [712, 1871]
    assert args.repeats == 3


def test_resolve_probe_paths_defaults_to_run_local_files(tmp_path):
    run_dir = tmp_path / "run-1"

    paths = resolve_probe_paths(run_dir)

    assert paths.rows_path == run_dir / "stability_probe_rows.jsonl"
    assert paths.summary_path == run_dir / "stability_probe_summary.json"


def test_resolve_prompt_text_reads_candidate_prompt_from_artifacts(tmp_path):
    candidates_path = tmp_path / "candidates.json"
    candidates_path.write_text(
        '[{"current_candidate": "seed"}, {"current_candidate": "best"}]',
        encoding="utf-8",
    )
    args = parse_args(
        [
            "--run-dir",
            str(tmp_path / "run"),
            "--candidate-path",
            str(candidates_path),
            "--candidate-idx",
            "1",
            "--problem-id",
            "712",
        ]
    )

    assert resolve_prompt_text(args) == "best"


def test_resolve_prompt_text_returns_seed_prompt_in_seed_mode(tmp_path):
    args = parse_args(
        [
            "--run-dir",
            str(tmp_path / "run"),
            "--seed",
            "--problem-id",
            "561",
        ]
    )

    assert resolve_prompt_text(args) == SEED_PROMPT
