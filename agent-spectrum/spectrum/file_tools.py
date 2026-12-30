"""File tools for the points that don't ship any (p1 parts, p2 framework).

Deep Agents and OpenCode come with their own file tools, so the fact that this file
exists at all is part of the comparison: it's work the harness points do for you.
"""
from __future__ import annotations

from .common import WORKSPACE


def _safe_path(name: str):
    """Resolve `name` inside WORKSPACE, refusing anything that escapes it (e.g. "../x")."""
    path = (WORKSPACE / name).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()):
        raise ValueError(f"{name!r} is outside the working directory")
    return path


def list_files() -> list[str]:
    """List the files in the working directory."""
    return sorted(p.name for p in WORKSPACE.iterdir() if p.is_file() and not p.name.startswith("."))


def read_file(name: str) -> str:
    """Read a text file from the working directory.

    Args:
        name: File name, e.g. "orders.csv".
    """
    path = _safe_path(name)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {name!r}. Files: {list_files()}")
    return path.read_text()
