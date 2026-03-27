from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


def artifact_path(task_dir: Path, filename: str) -> Path:
    """Resolve an artifact path relative to a task directory."""

    return task_dir / filename


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@contextmanager
def tee_output(path: Path) -> Iterator[None]:
    """Add a file handler to the root logger for the duration of the block.

    This avoids replacing sys.stdout/stderr (which breaks Inspect AI's async
    display machinery) while still capturing log output to a trace file.
    All print() output from the main scripts also goes through the logger
    via the ``tee_print`` helper returned indirectly through the module-level
    ``tee_print`` function.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(message)s"))

    root = logging.getLogger()
    original_level = root.level
    if root.level > logging.INFO:
        root.setLevel(logging.INFO)
    root.addHandler(file_handler)
    try:
        yield
    finally:
        root.removeHandler(file_handler)
        file_handler.close()
        root.setLevel(original_level)


def tee_print(*args, **kwargs) -> None:
    """Print to both stdout and the root logger (which tee_output sends to file)."""
    import builtins

    msg = " ".join(str(a) for a in args)
    builtins.print(*args, **kwargs)
    logging.getLogger().info(msg)
