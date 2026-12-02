"""Shared helpers of the tests that run mmseqs or fake its output."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import pytest

from trizod.dataset import mmseqs as mm

requires_mmseqs = pytest.mark.skipif(
    shutil.which("mmseqs") is None, reason="mmseqs binary not found in PATH"
)

AA = "ACDEFGHIKLMNPQRSTVWY"


def rand_seq(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(AA) for _ in range(n))


def substitute(seq: str, positions) -> str:
    """Replace each listed position with a different residue."""
    s = list(seq)
    for p in positions:
        s[p] = AA[(AA.index(s[p]) + 7) % len(AA)]
    return "".join(s)


def leakage_row(**fields) -> str:
    """One line of a leakage search (``mm.LEAKAGE_FORMAT``)."""
    return "\t".join(str(fields[c]) for c in mm.LEAKAGE_FORMAT.split(",")) + "\n"


def fake_run(forward_rows: str, reverse_rows: str):
    """Stand-in for ``mm.run``: writes the canned hits of the search its
    command runs (forward when the query is the training FASTA)."""

    def run(cmd, log, append=False):
        out = Path(cmd[4])
        out.write_text(forward_rows if "train" in Path(cmd[2]).name else reverse_rows)

    return run


def write_chezod117(root: Path, released: dict | None, original: dict | None):
    """Write the CheZOD117 leakage targets of a test root where the chain
    reads them (:func:`trizod.dataset.paths.resolve_paths`): the released
    chains and the 117 original SETH sequences (None skips a file). Returns
    the resolved paths."""
    from trizod.dataset.paths import resolve_paths
    from trizod.io.fasta import write_fasta

    paths = resolve_paths(root=root)
    for records, path in (
        (released, paths.chezod117),
        (original, paths.chezod117_original),
    ):
        if records is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_fasta(records, path)
    return paths
