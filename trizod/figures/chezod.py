"""CheZOD1325 reproduction helpers.

CheZOD never used LACS. TriZOD's ``--rereference-mode potenci-only`` IS the
CheZOD-equivalent method (POTENCI random-coil + AIC offset correction + CheZOD
Z-score, per Nielsen 2016); LACS is a TriZOD-only improvement and must be
EXCLUDED when reproducing CheZOD.

These helpers load CheZOD's published Z-scores and a TriZOD ``scores.json``,
align them per entry (the record with the most identical residues in the local
alignment, at the offset most of them share: :func:`best`), and classify the
agreement. The CLI that drives them into a summary report lives at
``scripts/validation/reproduce_chezod.py``.

The matching, step by step:

1. Each published CheZOD1325 sequence is aligned to every record of its BMRB
   entry in the ``scores.json`` (:func:`trizod.align.local_align`:
   Smith-Waterman, BLOSUM62 with X = 0, gap open 11 and extend 1, so a gap of
   k positions scores -(10 + k)).
2. The record with the most identical aligned residues is kept; on a tie, the
   first in file order (:func:`best`).
3. Its residues are paired with the published ones without gaps, at the
   offset ``j - i`` that most identical pairs share (:func:`diagonal`). The
   pairing covers every residue that offset puts inside the record, not only
   the aligned stretch.
4. A residue is co-scored when both CheZOD1325 and TriZOD give it a Z-score
   (:func:`co_scored`; CheZOD's 999 counts as none). An entry's statistics
   need at least :data:`MIN_COMPARED_RESIDUES` co-scored residues
   (:func:`stats`); the call agreement of ``scripts/manuscript/make_numbers.py``
   (``call_agreement``) counts every co-scored residue, with no minimum.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from trizod.align import local_align
from trizod.offsets import max_abs_offset, off_sigma_col

ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]
NA = 999.0  # CheZOD sentinel for terminal / no-data residues

#: The POTENCI/AIC residual offsets, in SIGMA. This is the CheZOD-equivalent
#: quantity (CheZOD never ran LACS) and it is what the 2.0 threshold in
#: ``scripts/validation/reproduce_chezod.py`` is expressed in, matching
#: ``--max-offset``. Built from the shared helper so it cannot drift from the
#: emitter's spelling.
POTENCI_SIGMA_COLS = [off_sigma_col(a) for a in ATOMS]

#: :func:`stats` compares an entry only where both score at least this many residues.
MIN_COMPARED_RESIDUES = 5

#: :func:`classify`: an entry whose Pearson r is at least this is correlated.
CORRELATED_PEARSON = 0.9
#: :func:`classify`: a correlated entry agrees up to this MAE (Z units); above
#: it the two Z-score profiles are shifted against each other.
AGREE_MAX_MAE = 1.0
#: :func:`classify`: an uncorrelated entry up to this MAE is put down to low
#: variance (little to correlate), not to a genuine difference.
LOW_VARIANCE_MAX_MAE = 0.8
#: A genuine discrepancy is put down to the offset correction when the mean Z
#: shift (TriZOD - CheZOD) exceeds this in magnitude, or ...
OFFSET_DRIVEN_SHIFT_Z = 0.8
#: ... when the chain's largest POTENCI offset reaches this many sigma.
OFFSET_DRIVEN_POTENCI_SIGMA = 2.0


def _nonblank_lines(path: Path) -> list[str]:
    """The lines of ``path`` that are not blank, right-stripped, in file order."""
    with path.open() as fh:
        return [line.rstrip() for line in fh if line.strip()]


def load_chezod(chezod_dir: str | Path) -> dict[str, dict]:
    """Load CheZOD1325 published sequences + Z-scores from ``chezod_dir``.

    Reads ``allseqs1325.txt`` (``<id> <seq>``) line-aligned with
    ``allscores1325newest.txt`` (comma-separated Z, 999 = NA). Returns
    ``{entry_id: {"seq": str, "z": [float|None]}}``. The two non-numeric IDs
    (dss1, hmbdi) and entries whose score count differs from the sequence
    length are left out. Raises if the two files have different line counts.
    """
    chezod_dir = Path(chezod_dir)
    seqs = _nonblank_lines(chezod_dir / "allseqs1325.txt")
    scores = _nonblank_lines(chezod_dir / "allscores1325newest.txt")
    if len(seqs) != len(scores):
        raise ValueError(
            f"{chezod_dir}: {len(seqs)} sequence lines but {len(scores)} score lines"
        )
    out = {}
    for seq_line, score_line in zip(seqs, scores):
        parts = seq_line.split(None, 1)
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        seq = parts[1].replace(" ", "")
        vals = [
            float(v) for v in score_line.strip().strip("[]").split(",") if v.strip()
        ]
        if len(vals) == len(seq):
            out[parts[0]] = {"seq": seq, "z": [None if v == NA else v for v in vals]}
    return out


def load_trizod(path: str | Path, offsets: bool = True) -> dict[str, list[dict]]:
    """Load a TriZOD ``scores.json`` (JSONL) keyed by entry ID.

    Returns ``{entry_id: [{"seq", "z", "off"}, ...]}`` where ``off`` is the max
    absolute per-atom POTENCI offset for the record, in sigma.

    Raises if a record does not carry the offset columns at all: a scores.json
    written before they were renamed must be regenerated, not silently read as
    a set of perfectly-referenced chains. ``offsets=False`` reads only the
    sequence and the Z-scores (``off`` is None), for checks that need no
    offsets; :func:`summarize` needs them.
    """
    by_entry = {}
    with Path(path).open() as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            off = None
            if offsets:
                # None means every atom's offset is null, i.e. nothing measurable
                # -- distinct from a missing column (raises) and from a measured 0.0.
                off = max_abs_offset(rec, POTENCI_SIGMA_COLS)
                off = 0.0 if off is None else off
            by_entry.setdefault(str(rec["entryID"]), []).append(
                {"seq": rec["seq"] or "", "z": rec["zscores"] or [], "off": off}
            )
    return by_entry


def identical_pairs(a: str, b: str) -> list[tuple[int, int]]:
    """The pairs ``(i, j)`` of the local alignment of ``a`` on ``b``
    (:func:`trizod.align.local_align`) that hold the same letter."""
    return [(i, j) for i, j in local_align(a, b).pairs if a[i] == b[j]]


def diagonal(pairs: list[tuple[int, int]]) -> int:
    """The ungapped offset ``j - i`` that most of ``pairs`` (increasing) share.

    Ties go to the offset of the longest run of consecutive pairs (the first
    such run); no pair: 0."""
    if not pairs:
        return 0
    count = Counter(j - i for i, j in pairs)
    top = max(count.values())
    runs: list[list[int]] = []  # [offset, length] of each run, in order
    for k, (i, j) in enumerate(pairs):
        if k and pairs[k - 1] == (i - 1, j - 1):
            runs[-1][1] += 1
        else:
            runs.append([j - i, 1])
    return max((r for r in runs if count[r[0]] == top), key=lambda r: r[1])[0]


def best(cz: dict, recs: list[dict]) -> tuple[dict | None, int]:
    """Return (record, offset): the TriZOD record whose sequence best matches the
    CheZOD sequence, and the ungapped offset that puts CheZOD residue ``k`` on
    record residue ``k + offset``.

    Each record is aligned to the CheZOD sequence (:func:`identical_pairs`); the
    record with the most identical pairs wins (ties: the first). The offset is
    the one most of them share (:func:`diagonal`). No record: ``(None, 0)``."""
    best_n, best_offset, best_rec = -1, 0, None
    for rec in recs:
        pairs = identical_pairs(cz["seq"], rec["seq"])
        if len(pairs) > best_n:
            best_n, best_offset, best_rec = len(pairs), diagonal(pairs), rec
    return best_rec, best_offset


def co_scored(cz: dict, recs: list[dict]) -> tuple | None:
    """The residues CheZOD and the best TriZOD record (:func:`best`) both score:
    ``(rec, pos, cz_z, tz_z)``, with ``pos`` the 1-based CheZOD residue numbers
    and ``cz_z``, ``tz_z`` the two Z-scores there (lists). None for no record."""
    rec, off = best(cz, recs)
    if rec is None:
        return None
    pos, cz_z, tz_z = [], [], []
    for k, cv in enumerate(cz["z"]):
        m = k + off
        if 0 <= m < len(rec["z"]) and cv is not None and rec["z"][m] is not None:
            pos.append(k + 1)
            cz_z.append(cv)
            tz_z.append(rec["z"][m])
    return rec, pos, cz_z, tz_z


def stats(cz: dict, recs: list[dict]) -> dict | None:
    """Per-entry concordance stats between CheZOD and the best TriZOD record.

    The residues compared are those both score (:func:`co_scored`).
    Returns None for no record or for fewer than :data:`MIN_COMPARED_RESIDUES` of
    them. Besides the statistics, the result holds the compared residues themselves:
    ``pos`` (1-based CheZOD residue numbers), ``cz`` and ``tz`` (the CheZOD and the
    TriZOD Z-scores there)."""
    found = co_scored(cz, recs)
    if found is None:
        return None
    rec, pos, cz_z, tz_z = found
    if len(cz_z) < MIN_COMPARED_RESIDUES:
        return None
    cz_z, tz_z = np.array(cz_z, float), np.array(tz_z, float)
    abs_err = np.abs(cz_z - tz_z)
    return {
        "rec": rec,
        "pearson": float(pearsonr(cz_z, tz_z)[0]),
        "mae": float(np.mean(abs_err)),
        "max_abs_err": float(np.max(abs_err)),
        "mean_shift": float(tz_z.mean() - cz_z.mean()),
        "n": len(cz_z),
        "seq_match": cz["seq"] == rec["seq"],
        "pos": np.array(pos),
        "cz": cz_z,
        "tz": tz_z,
    }


def classify(p: float, m: float) -> str:
    """Bucket a (pearson ``p``, mae ``m``) pair into agree / offset_shift /
    low_variance / genuine, at :data:`CORRELATED_PEARSON`, :data:`AGREE_MAX_MAE`
    and :data:`LOW_VARIANCE_MAX_MAE`."""
    if p >= CORRELATED_PEARSON and m <= AGREE_MAX_MAE:
        return "agree"
    if p >= CORRELATED_PEARSON and m > AGREE_MAX_MAE:
        return "offset_shift"
    if p < CORRELATED_PEARSON and m <= LOW_VARIANCE_MAX_MAE:
        return "low_variance"
    return "genuine"


def summarize(chezod: dict, trizod: dict, label: str) -> tuple[dict, list[dict]]:
    """Aggregate per-entry concordance into a summary dict + sorted genuine list."""
    cats, maes, genuine = {}, [], []
    for eid, cz in chezod.items():
        recs = trizod.get(eid)
        if not recs:
            continue
        entry_stats = stats(cz, recs)
        if entry_stats is None:
            continue
        category = classify(entry_stats["pearson"], entry_stats["mae"])
        cats[category] = cats.get(category, 0) + 1
        maes.append(entry_stats["mae"])
        if category == "genuine":
            genuine.append(
                {
                    "bmrb_id": eid,
                    "pearson": round(entry_stats["pearson"], 3),
                    "mae": round(entry_stats["mae"], 3),
                    "mean_shift_tz_minus_cz": round(entry_stats["mean_shift"], 2),
                    "max_potenci_off": round(entry_stats["rec"]["off"], 2),
                    "seq_match": entry_stats["seq_match"],
                    "n": entry_stats["n"],
                }
            )
    maes = np.array(maes)
    if maes.size == 0:
        # No CheZOD entry matched a TriZOD record with >=5 comparable residues
        # (empty / mismatched scores.json): return a zeroed summary instead of
        # dividing by len(maes) == 0 or calling np.percentile on an empty array.
        return {
            "label": label,
            "n": 0,
            "categories": cats,
            "mae_median": None,
            "mae_q3": None,
            "mae_p95": None,
            "consistent_frac": None,
        }, []
    return {
        "label": label,
        "n": int(len(maes)),
        "categories": cats,
        "mae_median": round(float(np.median(maes)), 3),
        "mae_q3": round(float(np.percentile(maes, 75)), 3),
        "mae_p95": round(float(np.percentile(maes, 95)), 3),
        "consistent_frac": round(
            (
                cats.get("agree", 0)
                + cats.get("low_variance", 0)
                + cats.get("offset_shift", 0)
            )
            / len(maes),
            3,
        ),
    }, sorted(genuine, key=lambda x: -x["mae"])
