"""Reader of the hand-curated, committed TSVs of ``trizod/dataset/data``, and
the table of chains kept out of training by hand (:func:`load_excluded`)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def load_curated(path: Path, cls, columns, key, noun: str, field: str, allowed) -> dict:
    """Read a curated TSV (``#`` lines are comments) as ``{key(row): row}``,
    each row an instance of the dataclass ``cls`` whose fields are ``columns``.

    Raises ``ValueError`` on a malformed header, a ``field`` outside
    ``allowed`` or a duplicated key (a ``noun``), rather than silently applying
    the wrong list.
    """
    out: dict = {}
    header = None
    for lineno, raw in enumerate(path.read_text().splitlines(), start=1):
        if not raw.strip() or raw.startswith("#"):
            continue
        fields = raw.split("\t")
        if header is None:
            header = tuple(fields)
            if header != columns:
                raise ValueError(f"{path}:{lineno}: header {header} != {columns}")
            continue
        if len(fields) != len(columns):
            raise ValueError(
                f"{path}:{lineno}: expected {len(columns)} tab-separated "
                f"fields, got {len(fields)}"
            )
        row = cls(*(f.strip() for f in fields))
        value = getattr(row, field)
        if value not in allowed:
            raise ValueError(f"{path}:{lineno}: {field} {value!r} not in {allowed}")
        if key(row) in out:
            raise ValueError(f"{path}:{lineno}: duplicate {noun} {key(row)}")
        out[key(row)] = row
    if header is None:
        raise ValueError(f"{path}: no header row")
    return out


# --------------------------------------------------------------------------- #
# chains kept out of training by hand
# --------------------------------------------------------------------------- #

#: Chains whose deposited shifts are known to be wrong. ``trizod dataset build``
#: keeps them out of every tier pool (split ``excluded``, no training set);
#: ``trizod dataset finalize`` lists each in ``known_issues.tsv`` with its reason.
EXCLUDED_TSV = Path(__file__).parent / "data" / "excluded_chains.tsv"
EXCLUDED_COLUMNS = ("chain_id", "reason", "evidence", "date")
#: Why a chain is excluded; the known issue is ``excluded_<reason>``.
EXCLUSION_REASONS = ("wrong_shifts",)


@dataclass(frozen=True)
class ExcludedChain:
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
