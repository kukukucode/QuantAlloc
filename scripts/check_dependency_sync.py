"""pyproject.toml と requirements.txt の依存定義が一致するか検証する。

pyproject.toml を正本とし、requirements.txt はローカル実行・CI 向けの
runtime / local / dev 全依存の写しである。依存を変更したら両方を直し、このスクリプト（または
tests/test_dependency_sync.py 経由の pytest）で一致を確認すること。

使い方:
    python scripts/check_dependency_sync.py

終了コード: 一致すれば 0、ずれていれば 1。
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_NAME_RE = re.compile(r"^\s*([A-Za-z0-9._-]+)\s*(.*)$")


def normalize_dependency(spec: str) -> tuple[str, str]:
    """依存文字列を (正規化した名前, 空白を除いたバージョン指定) にする。"""
    match = _NAME_RE.match(spec)
    if match is None:
        raise ValueError(f"依存文字列を解釈できません: {spec!r}")
    name = re.sub(r"[-_.]+", "-", match.group(1)).lower()
    return name, re.sub(r"\s+", "", match.group(2))


def load_pyproject_dependencies(pyproject_path: Path) -> set[tuple[str, str]]:
    """pyproject.toml の runtime と全依存グループを正規化した集合で返す。"""
    with pyproject_path.open("rb") as fh:
        data = tomllib.load(fh)
    specs = list(data["project"]["dependencies"])
    for group in data.get("dependency-groups", {}).values():
        specs.extend(group)
    return {normalize_dependency(spec) for spec in specs}


def load_requirements_dependencies(requirements_path: Path) -> set[tuple[str, str]]:
    """requirements.txt の依存（コメント・空行を除く）を正規化した集合で返す。"""
    deps = set()
    for line in requirements_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            deps.add(normalize_dependency(stripped))
    return deps


def find_mismatches(
    pyproject_deps: set[tuple[str, str]],
    requirements_deps: set[tuple[str, str]],
) -> list[str]:
    """両者にしかない依存を説明する文字列のリストを返す（一致すれば空）。"""
    problems = []
    for name, spec in sorted(pyproject_deps - requirements_deps):
        problems.append(f"requirements.txt に不足: {name}{spec}")
    for name, spec in sorted(requirements_deps - pyproject_deps):
        problems.append(f"pyproject.toml に不足: {name}{spec}")
    return problems


def main() -> int:
    problems = find_mismatches(
        load_pyproject_dependencies(REPO_ROOT / "pyproject.toml"),
        load_requirements_dependencies(REPO_ROOT / "requirements.txt"),
    )
    if problems:
        print("依存定義が一致しません:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("pyproject.toml と requirements.txt の依存定義は一致しています。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
