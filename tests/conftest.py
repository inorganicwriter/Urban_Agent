"""Pytest configuration: repository outputs are redirected to a temporary directory during tests."""

from pathlib import Path

import pytest

from urban_resilience.config import ProjectPaths


@pytest.fixture(autouse=True)
def isolate_test_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Points ``ProjectPaths.OUTPUTS_DIR`` at a temporary directory (module-level paths captured at import time are
    not affected, so tests pass explicit output paths)."""
    monkeypatch.setattr(ProjectPaths, "OUTPUTS_DIR", tmp_path / "outputs")
    yield
