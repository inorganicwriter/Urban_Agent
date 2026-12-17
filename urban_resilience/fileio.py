"""Atomic file writes: an interrupted download or save never leaves a partial file under the final name."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator


@contextmanager
def atomic_path(target: Path | str) -> Iterator[Path]:
    """Yields a temporary sibling of ``target`` to write to; when the block finishes it replaces ``target`` in one step
    (``os.replace``). If the block fails, the temporary file is removed and ``target`` is left as it was."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.part")
    try:
        yield tmp
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_text_atomic(path: Path | str, text: str, encoding: str = "utf-8") -> None:
    """``Path.write_text`` that never leaves a half-written file behind."""
    with atomic_path(path) as tmp:
        tmp.write_text(text, encoding=encoding)
