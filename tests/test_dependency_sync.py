"""pyproject.toml と requirements.txt の依存定義の一致を保証するテスト。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_sync_module():
    spec = importlib.util.spec_from_file_location(
        "check_dependency_sync",
        REPO_ROOT / "scripts" / "check_dependency_sync.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_requirements_match_pyproject() -> None:
    sync = _load_sync_module()
    problems = sync.find_mismatches(
        sync.load_pyproject_dependencies(REPO_ROOT / "pyproject.toml"),
        sync.load_requirements_dependencies(REPO_ROOT / "requirements.txt"),
    )
    assert problems == []


def test_normalize_dependency_ignores_spacing_and_case() -> None:
    sync = _load_sync_module()
    assert sync.normalize_dependency("FastAPI >= 0.165, < 1") == (
        "fastapi",
        ">=0.165,<1",
    )
    assert sync.normalize_dependency("scikit-learn") == ("scikit-learn", "")


def test_find_mismatches_reports_both_directions() -> None:
    sync = _load_sync_module()
    problems = sync.find_mismatches(
        {("numpy", ""), ("fastapi", ">=0.165,<1")},
        {("numpy", ""), ("fastapi", ">=0.115,<1"), ("ruff", "")},
    )
    assert problems == [
        "requirements.txt に不足: fastapi>=0.165,<1",
        "pyproject.toml に不足: fastapi>=0.115,<1",
        "pyproject.toml に不足: ruff",
    ]
