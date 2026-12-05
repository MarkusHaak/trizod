#!/usr/bin/env python3
"""Re-verify TriZOD parsing/scoring against the CheZOD1325 reference.

Context
-------
The original TriZOD report claims TriZOD's NMR-STAR parser is more correct than
CheZOD's (which mis-associated 11 and errored on 5 entries of the 1325-protein
set, and cannot read ~1700 modern entries). Reproducing the EXACT 11+5 counts
needs CheZOD's own parser (not available here). What we CAN do with the fetched
CheZOD reference Z-scores is a concordance analysis:

  1. Coverage  — how many CheZOD1325 entries does TriZOD also score?
  2. Sequence  — do TriZOD and CheZOD agree on the sequence per entry?
                 (referencing-independent: the direct parsing/association check)
  3. Z-scores  — per-residue concordance on sequence-matched entries.
                 Divergences are split by each entry's max |total offset| in
                 ppm (``total_off_<atom>_ppm``, LACS *and* the POTENCI residual
                 correction — both move the shifts, so LACS alone understates
                 how far a chain was re-referenced):
                 large total offset => divergence is TriZOD re-referencing
                 (a correction, e.g. alpha-synuclein), not a parse error;
                 small total offset + low correlation => candidate genuine
                 discrepancy / CheZOD mis-association.

Inputs
------
* data/external/chezod/protein_nmr_1325/allseqs1325.txt        (<BMRB_ID> <seq>)
* data/external/chezod/protein_nmr_1325/allscores1325newest.txt (line-aligned z, 999=NA)
* data/interim/scored/unfiltered/scores.json                  (TriZOD scores, JSONL)

Outputs (under data/interim/chezod_verification/, gitignored)
-----------------------------------------------------------------
* per_entry.csv   — one row per CheZOD entry with match + concordance stats
* summary.json    — aggregate counts and distributions
Prints a human-readable summary to stdout.
"""

from __future__ import annotations

import csv
import json
from types import SimpleNamespace

import numpy as np
from scipy.stats import pearsonr, spearmanr

from trizod import paths
from trizod.figures.chezod import load_chezod
from trizod.offsets import max_abs_offset, total_off_ppm_col

CHEZOD = paths.EXT_CHEZOD_1325
TRIZOD_SCORES = paths.INTERIM_SCORED / "unfiltered" / "scores.json"
OUT = paths.INTERIM_CHEZOD_VERIFICATION

ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]
LOW_CORR = 0.5  # flag matched entries below this Pearson r
SMALL_REREF = 0.5  # |total offset| (ppm) below which divergence is NOT re-ref
MIN_COMPARED = 5  # fewer co-scored residues: no correlation
N_DISCREPANCIES_SHOWN = 15
PER_ENTRY_COLS = [
    "bmrb_id",
    "covered",
    "match",
    "len_chezod",
    "len_trizod",
    "n_compared",
    "pearson",
    "spearman",
    "mae",
    "max_total_off_ppm",
]

#: The question this script asks of the offsets is "how badly was this chain
#: re-referenced", so it reads the TOTAL applied offset in ppm, not the LACS
#: term alone -- the POTENCI residual correction moves the shifts too, and
#: reading only LACS misclassified those entries as genuine discrepancies.
TOTAL_PPM_COLS = [total_off_ppm_col(a) for a in ATOMS]


def load_trizod() -> dict[str, list[dict]]:
    """TriZOD records per BMRB entry ID: sequence, Z-scores (None = unscored) and the
    largest |total offset| in ppm over the backbone atoms (0.0 when none was measurable)."""
    by_entry: dict[str, list[dict]] = {}
    with TRIZOD_SCORES.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            eid = str(r["entryID"])
            # Raises if the column is absent (a pre-rename scores.json must be
            # regenerated); None only when nothing was measurable at all.
            max_reref = max_abs_offset(r, TOTAL_PPM_COLS)
            by_entry.setdefault(eid, []).append(
                {
                    "seq": r["seq"] or "",
                    "z": r["zscores"] or [],
                    "max_reref": 0.0 if max_reref is None else max_reref,
                }
            )
    return by_entry


def _n_identical(seq: str, ref: str) -> int:
    """Residues of ``seq`` identical to ``ref`` at the same position."""
    return sum(a == b for a, b in zip(seq, ref))


def best_record(cz_seq: str, recs: list[dict]) -> tuple[dict | None, str]:
    """Pick the TriZOD record best matching the CheZOD sequence: an exact match, else the
    same-length record with the most identical residues, else the first record. Returns the
    record and the match class."""
    exact = [r for r in recs if r["seq"] == cz_seq]
    if exact:
        return exact[0], "exact"
    same_len = [r for r in recs if len(r["seq"]) == len(cz_seq)]
    if same_len:
        best = max(same_len, key=lambda r: _n_identical(r["seq"], cz_seq))
        ident = _n_identical(best["seq"], cz_seq) / len(cz_seq)
        return best, ("len_match_identical" if ident == 1.0 else "len_match_diff")
    return (recs[0] if recs else None), "len_mismatch"


def concordance(cz_z: list, tz_z: list) -> dict:
    """Pearson r, Spearman rho and MAE of the residues both Z lists score (position by
    position); None below MIN_COMPARED residues."""
    a, b = [], []
    for cz, tz in zip(cz_z, tz_z):
        if cz is not None and tz is not None:
            a.append(cz)
            b.append(tz)
    n = len(a)
    if n < MIN_COMPARED:
        return {"n": n, "pearson": None, "spearman": None, "mae": None}
    a_arr, b_arr = np.array(a), np.array(b)
    pear = float(pearsonr(a_arr, b_arr)[0])
    spear = float(spearmanr(a_arr, b_arr)[0])
    return {
        "n": n,
        "pearson": pear,
        "spearman": spear,
        "mae": float(np.mean(np.abs(a_arr - b_arr))),
    }


def compare_entries(chezod: dict, trizod: dict) -> list[dict]:
    """One row per CheZOD entry: whether TriZOD scored it, how the sequences match (best
    record, :func:`best_record`), the Z-score concordance and the record's largest total
    offset."""
    rows = []
    for bmrb_id, cz in chezod.items():
        recs = trizod.get(bmrb_id)
        if not recs:
            rows.append({"bmrb_id": bmrb_id, "covered": False, "match": "not_scored"})
            continue
        rec, match = best_record(cz["seq"], recs)
        conc = concordance(cz["z"], rec["z"]) if rec else {"n": 0}
        rows.append(
            {
                "bmrb_id": bmrb_id,
                "covered": True,
                "match": match,
                "len_chezod": len(cz["seq"]),
                "len_trizod": len(rec["seq"]) if rec else 0,
                "n_compared": conc.get("n"),
                "pearson": conc.get("pearson"),
                "spearman": conc.get("spearman"),
                "mae": conc.get("mae"),
                "max_total_off_ppm": round(rec["max_reref"], 3) if rec else None,
            }
        )
    return rows


def write_per_entry(rows: list[dict], path) -> None:
    """per_entry.csv: one row per CheZOD entry, the columns PER_ENTRY_COLS."""
    cols = PER_ENTRY_COLS
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})


def classify(rows: list[dict]) -> SimpleNamespace:
    """The entries of ``rows`` by coverage and sequence match; on the sequence-matched
    entries with a correlation, their Pearson r (``pear``) and the low-correlation ones,
    split by the size of the total offset (``low_reref``, ``low_genuine``)."""
    covered = [r for r in rows if r.get("covered")]
    exact = [r for r in covered if r["match"] == "exact"]
    len_ident = [r for r in covered if r["match"] == "len_match_identical"]
    seq_ok = exact + len_ident  # sequence agrees residue-for-residue
    with_corr = [r for r in seq_ok if r.get("pearson") is not None]
    low = [r for r in with_corr if r["pearson"] < LOW_CORR]
    return SimpleNamespace(
        covered=covered,
        not_scored=[r for r in rows if not r.get("covered")],
        exact=exact,
        len_ident=len_ident,
        len_diff=[r for r in covered if r["match"] == "len_match_diff"],
        len_mis=[r for r in covered if r["match"] == "len_mismatch"],
        with_corr=with_corr,
        pear=np.array([r["pearson"] for r in with_corr]),
        low=low,
        low_reref=[r for r in low if (r["max_total_off_ppm"] or 0) >= SMALL_REREF],
        low_genuine=[r for r in low if (r["max_total_off_ppm"] or 0) < SMALL_REREF],
    )


def build_summary(chezod: dict, g: SimpleNamespace) -> dict:
    """summary.json: coverage, sequence-match counts, the Z-score concordance on the
    sequence-matched entries and the candidate discrepancies (``g`` of :func:`classify`)."""
    pear = g.pear
    return {
        "chezod_entries": len(chezod),
        "covered_by_trizod": len(g.covered),
        "not_scored_by_trizod": [r["bmrb_id"] for r in g.not_scored],
        "sequence_match": {
            "exact": len(g.exact),
            "len_match_identical": len(g.len_ident),
            "len_match_diff": len(g.len_diff),
            "len_mismatch": len(g.len_mis),
        },
        "zscore_concordance_on_seq_matched": {
            "n_entries": len(g.with_corr),
            "pearson_median": float(np.median(pear)) if len(pear) else None,
            "pearson_q1": float(np.percentile(pear, 25)) if len(pear) else None,
            "pearson_q3": float(np.percentile(pear, 75)) if len(pear) else None,
            "pearson_mean": float(np.mean(pear)) if len(pear) else None,
            "n_low_corr": len(g.low),
            "n_low_corr_reref_explained": len(g.low_reref),
            "n_low_corr_candidate_discrepancy": len(g.low_genuine),
        },
        "low_corr_candidate_discrepancies": sorted(
            (
                {
                    "bmrb_id": r["bmrb_id"],
                    "pearson": round(r["pearson"], 3),
                    "max_total_off_ppm": r["max_total_off_ppm"],
                    "n": r["n_compared"],
                }
                for r in g.low_genuine
            ),
            key=lambda x: x["pearson"],
        ),
    }


def print_report(chezod: dict, g: SimpleNamespace, summary: dict) -> None:
    """The human-readable summary on stdout."""
    pear = g.pear
    print("\n=== Coverage / parsing ===")
    print(f"  CheZOD1325 entries TriZOD also scored: {len(g.covered)}/{len(chezod)}")
    if g.not_scored:
        print(f"  NOT scored by TriZOD: {[r['bmrb_id'] for r in g.not_scored]}")
    print("\n=== Sequence concordance (parsing/association check) ===")
    print(f"  exact sequence match        : {len(g.exact)}")
    print(f"  length match, identical      : {len(g.len_ident)}")
    print(f"  length match, differing res  : {len(g.len_diff)}")
    print(f"  length mismatch              : {len(g.len_mis)}")
    print("\n=== Z-score concordance on sequence-matched entries ===")
    if len(pear):
        print(
            f"  entries compared: {len(g.with_corr)} | Pearson median "
            f"{np.median(pear):.3f} (Q1 {np.percentile(pear, 25):.3f}, "
            f"Q3 {np.percentile(pear, 75):.3f})"
        )
    print(
        f"  low-corr (r<{LOW_CORR}): {len(g.low)} "
        f"-> {len(g.low_reref)} explained by re-referencing "
        f"(|offset|>={SMALL_REREF} ppm), "
        f"{len(g.low_genuine)} candidate genuine discrepancies"
    )
    if summary["low_corr_candidate_discrepancies"]:
        print("  candidate discrepancies (low r, small total offset):")
        for r in summary["low_corr_candidate_discrepancies"][:N_DISCREPANCIES_SHOWN]:
            print(
                f"    bmr{r['bmrb_id']}: r={r['pearson']}, "
                f"maxOff={r['max_total_off_ppm']}ppm, n={r['n']}"
            )


def main() -> None:
    """Compare every CheZOD1325 entry with the TriZOD scores; write per_entry.csv and
    summary.json and print the summary."""
    OUT.mkdir(parents=True, exist_ok=True)
    chezod = load_chezod(CHEZOD)  # without the 2 non-numeric IDs (dss1, hmbdi)
    trizod = load_trizod()
    print(f"CheZOD1325 entries (numeric BMRB ID): {len(chezod)}")
    print(f"TriZOD unfiltered distinct entryIDs:  {len(trizod)}")

    rows = compare_entries(chezod, trizod)
    write_per_entry(rows, OUT / "per_entry.csv")
    g = classify(rows)
    summary = build_summary(chezod, g)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print_report(chezod, g, summary)
    print(f"\nWrote {OUT / 'per_entry.csv'} and {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
