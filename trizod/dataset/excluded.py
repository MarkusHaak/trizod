"""The chains kept out of training by hand (``data/excluded_chains.tsv``).

Chains whose deposited shifts are known to be wrong. ``trizod dataset build``
keeps them out of every tier pool (split ``excluded``, no training set);
``trizod dataset finalize`` lists each in ``known_issues.tsv`` with its reason.
Scoring never reads the table, so this module is outside the scoring stamp
(:mod:`trizod.dataset.scored`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from trizod.dataset.curated import load_curated

EXCLUDED_TSV = Path(__file__).parent / "data" / "excluded_chains.tsv"
EXCLUDED_COLUMNS = ("chain_id", "reason", "evidence", "date")
#: Why a chain is excluded; the known issue is ``excluded_<reason>``.
EXCLUSION_REASONS = ("wrong_shifts",)


@dataclass(frozen=True)
class ExcludedChain:
    """One row of the exclusion table (``EXCLUDED_COLUMNS``)."""

    chain_id: str
    reason: str
    evidence: str
    date: str


def load_excluded(path: Path | None = None) -> dict[str, ExcludedChain]:
    """Read the exclusion table (default: the committed one) as
    ``{chain_id: ExcludedChain}``."""
    return load_curated(
        EXCLUDED_TSV if path is None else Path(path),
        ExcludedChain,
        EXCLUDED_COLUMNS,
        key=lambda e: e.chain_id,
        noun="chain",
        field="reason",
        allowed=EXCLUSION_REASONS,
    )
