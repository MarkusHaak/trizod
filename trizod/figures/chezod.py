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


def load_chezod(chezod_dir):
    """Load CheZOD1325 published sequences + Z-scores from ``chezod_dir``.

    Reads ``allseqs1325.txt`` (``<id> <seq>``) line-aligned with
    ``allscores1325newest.txt`` (comma-separated Z, 999 = NA). Returns
    ``{entry_id: {"seq": str, "z": [float|None]}}``. The two non-numeric IDs
    (dss1, hmbdi) and entries whose score count differs from the sequence
    length are left out. Raises if the two files have different line counts.
    """
    chezod_dir = Path(chezod_dir)
    seqs, scores = (
        [x.rstrip() for x in (chezod_dir / name).open() if x.strip()]
        for name in ("allseqs1325.txt", "allscores1325newest.txt")
    )
    if len(seqs) != len(scores):
        raise ValueError(
            f"{chezod_dir}: {len(seqs)} sequence lines but {len(scores)} score lines"
        )
    out = {}
    for sl, scl in zip(seqs, scores):
        p = sl.split(None, 1)
        if len(p) < 2 or not p[0].isdigit():
            continue
        seq = p[1].replace(" ", "")
        vals = [float(v) for v in scl.strip().strip("[]").split(",") if v.strip()]
        if len(vals) == len(seq):
            out[p[0]] = {"seq": seq, "z": [None if v == NA else v for v in vals]}
    return out


def load_trizod(path, offsets: bool = True):
    """Load a TriZOD ``scores.json`` (JSONL) keyed by entry ID.

    Returns ``{entry_id: [{"seq", "z", "off"}, ...]}`` where ``off`` is the max
    absolute per-atom POTENCI offset for the record, in sigma.

    Raises if a record does not carry the offset columns at all: a scores.json
    written before they were renamed must be regenerated, not silently read as
    a set of perfectly-referenced chains. ``offsets=False`` reads only the
    sequence and the Z-scores (``off`` is None), for checks that need no
    offsets; :func:`summarize` needs them.
    """
    by = {}
    for line in Path(path).open():
        if not line.strip():
            continue
        r = json.loads(line)
        off = None
        if offsets:
            # None means every atom's offset is null, i.e. nothing measurable --
            # distinct from a missing column (raises) and from a measured 0.0.
            off = max_abs_offset(r, POTENCI_SIGMA_COLS)
            off = 0.0 if off is None else off
        by.setdefault(str(r["entryID"]), []).append(
            {"seq": r["seq"] or "", "z": r["zscores"] or [], "off": off}
        )
    return by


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


def best(cz, recs):
    """Return (record, offset): the TriZOD record whose sequence best matches the
    CheZOD sequence, and the ungapped offset that puts CheZOD residue ``k`` on
    record residue ``k + offset``.

    Each record is aligned to the CheZOD sequence (:func:`identical_pairs`); the
    record with the most identical pairs wins (ties: the first). The offset is
    the one most of them share (:func:`diagonal`)."""
    bn, bo, br = -1, 0, None
    for r in recs:
        pairs = identical_pairs(cz["seq"], r["seq"])
        if len(pairs) > bn:
            bn, bo, br = len(pairs), diagonal(pairs), r
    return br, bo


def stats(cz, recs):
    """Per-entry concordance stats between CheZOD and the best TriZOD record.

    The residues compared are those both score, after the alignment of :func:`best`.
    Returns None for fewer than 5 of them. Besides the statistics, the result holds
    the compared residues themselves: ``pos`` (1-based CheZOD residue numbers),
    ``cz`` and ``tz`` (the CheZOD and the TriZOD Z-scores there)."""
    rec, off = best(cz, recs)
    pos, a, b = [], [], []
    for k, cv in enumerate(cz["z"]):
        m = k + off
        if 0 <= m < len(rec["z"]) and cv is not None and rec["z"][m] is not None:
            pos.append(k + 1)
            a.append(cv)
            b.append(rec["z"][m])
    if len(a) < 5:
        return None
    a, b = np.array(a, float), np.array(b, float)
    d = np.abs(a - b)
    return {
        "rec": rec,
        "pearson": float(pearsonr(a, b)[0]),
        "mae": float(np.mean(d)),
        "max_abs_err": float(np.max(d)),
        "mean_shift": float(b.mean() - a.mean()),
        "n": len(a),
        "seq_match": cz["seq"] == rec["seq"],
        "pos": np.array(pos),
        "cz": a,
        "tz": b,
    }


def classify(p, m):
    """Bucket an (pearson, mae) pair into agree / offset_shift / low_variance / genuine."""
    if p >= 0.9 and m <= 1.0:
        return "agree"
    if p >= 0.9 and m > 1.0:
        return "offset_shift"
    if p < 0.9 and m <= 0.8:
        return "low_variance"
    return "genuine"


def summarize(chezod, trizod, label):
    """Aggregate per-entry concordance into a summary dict + sorted genuine list."""
    cats, maes, genuine = {}, [], []
    for eid, cz in chezod.items():
        recs = trizod.get(eid)
        if not recs:
            continue
        s = stats(cz, recs)
        if s is None:
            continue
        c = classify(s["pearson"], s["mae"])
        cats[c] = cats.get(c, 0) + 1
        maes.append(s["mae"])
        if c == "genuine":
            genuine.append(
                {
                    "bmrb_id": eid,
                    "pearson": round(s["pearson"], 3),
                    "mae": round(s["mae"], 3),
                    "mean_shift_tz_minus_cz": round(s["mean_shift"], 2),
                    "max_potenci_off": round(s["rec"]["off"], 2),
                    "seq_match": s["seq_match"],
                    "n": s["n"],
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
