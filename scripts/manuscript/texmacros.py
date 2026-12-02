"""Shared pieces of the ``numbers*.tex`` generators in this folder.

``I`` formats an integer as the macros print it; :func:`write_macros` writes one
``\\newcommand`` per number, the layout of ``numbers_ablation.tex``,
``numbers_disprot.tex`` and ``numbers_cys.tex``.
"""

from __future__ import annotations

from pathlib import Path


def I(n) -> str:  # noqa: E743 -- integer with LaTeX thousands separators
    """``16{,}851``; a negative value as ``\\ensuremath{-}1{,}234``."""
    n = int(round(float(n)))
    s = f"{abs(n):,}".replace(",", "{,}")
    return (r"\ensuremath{-}" if n < 0 else "") + s


def write_macros(path: Path, header: list[str], macros: dict, src: str) -> None:
    """Write ``header`` (comment lines) and one ``\\newcommand`` per entry of ``macros``
    (``name -> (value, comment)``), each line ending in ``% <comment> | <src>``."""
    lines = list(header)
    lines += [
        rf"\newcommand{{\{k}}}{{{v}}} % {c} | {src}" for k, (v, c) in macros.items()
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")
