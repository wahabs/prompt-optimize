from __future__ import annotations

import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_aime_dry_run_succeeds_without_loading_remote_datasets():
    result = subprocess.run(
        [sys.executable, "aime/main.py", "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "AIME scaffold is in place." in result.stdout
    assert "best_prompt.txt" in result.stdout
    assert "temperature" in result.stdout
    assert "seed" in result.stdout


def test_apps_dry_run_succeeds_without_loading_remote_datasets():
    result = subprocess.run(
        [sys.executable, "apps/main.py", "--dry-run"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "APPS scaffold is in place." in result.stdout
    assert "best_prompt.txt" in result.stdout
