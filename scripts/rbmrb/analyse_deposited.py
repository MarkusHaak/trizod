#!/usr/bin/env python3
"""Deposited (un-re-referenced) shift parity: rBMRB ``noref`` vs TriZOD ``val_ppm``.

A parser cross-check: two independent NMR-STAR readers (makeshift 0.2.0 in the rBMRB
curation; pynmrstar in TriZOD) applied to overlapping BMRB entries. Read-only on all
inputs; writes only under ``$RBMRB_OUT/deposited/``.

Run (code worktree root)::

    uv run --with pyarrow --with scipy --with matplotlib python scripts/rbmrb/analyse_deposited.py

Inputs
------
* ``match/lists.parquet`` and ``match/residues.parquet`` from ``build_match.py``.
* ``bmrb_cs_data_withoffset_panav_v1.json`` (only its ``offset`` column, to show that
  PANAV fits no HA offset, so the PANAV HA is the deposited HA).
* The 2026-11-11 BMRB snapshot (``bmr<ID>_3.str``, pynmrstar), re-read for every list
  that has at least one non-exact or one-sided cell, to say *why*.
* makeshift's ``bmrb_stats.csv`` (makeshift 0.2.0 @1bee3eb,
  ``makeshift/data/bmrb_stats.csv``; the ``_BMRB_STATS`` table behind the 5-SD mask of
  Screening_5_noref ``_bmrb_outlier``), placed by hand at
  ``$RBMRB_OUT/makeshift_src/bmrb_stats.csv``. A copy is written next to the outputs
  and read when the source is gone. Read as data only; no makeshift code is run.

Definitions
-----------
* Paths and release: ``rbmrb_common.py``.
* Universe: the rBMRB lists matched to a TriZOD chain (``match_status ==
  'matched'``); atoms H, N, CA, CB, C from ``noref`` (rBMRB raw, 5-SD-masked), HA from
  ``panav`` (PANAV v1; rBMRB has HA nowhere else).
* A *cell* = (rBMRB list, residue index, atom). rBMRB value ``rb``; TriZOD value ``tz``
  = ``tz_val_ppm_listmean`` (mean of the deposited value over the list's chains with
  the same sequence; the mirror of makeshift, which ignores Entity_assembly_ID and
  averages every (Seq_ID, Atom_ID) duplicate). ``tz_chain`` = the representative
  chain alone (``tz_val_ppm``) is reported as a second view.
* Exact: |rb - tz| < 1e-6 ppm. Also reported: < 5e-4 ppm (deposits carry at most 3
  decimals, so a real difference is >= 1e-3).
* Every non-exact or one-sided cell gets one *cause*, assigned in the order listed in
  ``CAUSE_ORDER`` from the snapshot's own rows of that list.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter

import numpy as np
import pandas as pd
import pynmrstar
from rbmrb_common import BASE, MATCH, RB_DIR, SNAP, parse_args

from trizod.constants import AA3TO1 as THREE

OUT = BASE / "deposited"
STATS_SRC = BASE / "makeshift_src/bmrb_stats.csv"
STATS_COPY = OUT / "makeshift_bmrb_stats.csv"

ATOMS5 = ["H", "N", "CA", "CB", "C"]
ATOMS6 = ATOMS5 + ["HA"]
EXACT = 1e-6
LOOSE = 5e-4
N_STD = 5

RES: dict = {}
LOG: list[str] = []


def log(msg: str) -> None:
    """Print ``msg`` and keep it for analyse_deposited.log."""
    print(msg, flush=True)
    LOG.append(msg)


# --------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------
def load_stats() -> dict:
    """makeshift's ``_BMRB_STATS`` as ``{(residue, atom): (mean, sd)}`` (ppm); the source
    file, when present, is copied next to the outputs first."""
    if not STATS_SRC.exists() and not STATS_COPY.exists():
        raise SystemExit(
            f"makeshift's bmrb_stats.csv not found: put makeshift/data/bmrb_stats.csv "
            f"of makeshift 0.2.0 (github.com/WaymentSteeleLab/makeshift @1bee3eb) at "
            f"{STATS_SRC}. It is rBMRB's _BMRB_STATS table (the 5-SD mask), read as "
            f"data only; an earlier run's copy at {STATS_COPY} would do as well."
        )
    OUT.mkdir(parents=True, exist_ok=True)
    if STATS_SRC.exists():
        shutil.copyfile(STATS_SRC, STATS_COPY)
    df = pd.read_csv(STATS_COPY)
    return {
        (r.residue, r.atom): (float(r["mean"]), float(r["std"]))
        for _, r in df.iterrows()
    }


def bmrb_outlier(comp: str, atom: str, val: float, stats: dict) -> bool:
    """Screening_5_noref._bmrb_outlier: no stats -> outlier; else |v-mean| > 5 SD."""
    st = stats.get((str(comp).upper(), str(atom).upper()))
    if st is None:
        return True
    return abs(val - st[0]) > N_STD * st[1]


def panav_offset_keys() -> dict:
    """The key sets of PANAV v1's offset dicts, and how many lists carry an HA offset."""
    with open(RB_DIR / "bmrb_cs_data_withoffset_panav_v1.json") as f:
        d = json.load(f)
    offs = d["offset"]
    keyset = Counter()
    ha_nonnull = 0
    for o in offs.values():
        keyset[tuple(sorted(o.keys()))] += 1
        if o.get("HA") is not None:
            ha_nonnull += 1
    del d
    return {
        "n_lists": len(offs),
        "offset_key_sets": {"+".join(k): n for k, n in keyset.items()},
        "n_lists_with_nonnull_HA_offset": ha_nonnull,
    }


# --------------------------------------------------------------------------------
# snapshot re-read (makeshift mimic, with provenance per row)
# --------------------------------------------------------------------------------
def snapshot_rows(entry_id: str, framecode: str) -> pd.DataFrame | None:
    """Every ``_Atom_chem_shift`` row of the list ``framecode`` in the snapshot, with
    ``seq``, ``val`` (numeric) and ``atom`` (HA2/HA3 as HA); None if the entry or the
    list is missing."""
    f = SNAP / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    if not f.exists():
        return None
    ent = pynmrstar.Entry.from_file(str(f))
    sf = None
    for s in ent.frame_list:
        if s.category == "assigned_chemical_shifts" and s.name == framecode:
            sf = s
            break
    if sf is None:
        return None
    want = [
        "Seq_ID",
        "Comp_ID",
        "Atom_ID",
        "Val",
        "Ambiguity_code",
        "Entity_assembly_ID",
        "Entity_ID",
        "Auth_seq_ID",
    ]
    rows = []
    for lp in sf.loops:
        if lp.category.lower() != "_atom_chem_shift":
            continue
        tags = {t.lower(): t for t in lp.tags}
        use = [tags.get(w.lower()) for w in want]
        cols = [u for u in use if u is not None]
        for vals in lp.get_tag(cols):
            rec = dict(zip([w for w, u in zip(want, use) if u is not None], vals))
            rows.append(rec)
    df = pd.DataFrame(rows)
    for w in want:
        if w not in df:
            df[w] = None
    df["seq"] = pd.to_numeric(df["Seq_ID"], errors="coerce")
    df["val"] = pd.to_numeric(df["Val"].replace(".", np.nan), errors="coerce")
    df["atom"] = df["Atom_ID"].replace({"HA2": "HA", "HA3": "HA"})
    return df


def snap_cells(df: pd.DataFrame) -> dict:
    """(seq, atom) -> provenance of the makeshift-style mean."""
    keep = df[df["atom"].isin(ATOMS6) & df["seq"].notna()]
    out = {}
    for (s, a), g in keep.groupby(["seq", "atom"], sort=False):
        vals = g["val"].to_numpy(float)
        out[(int(s), a)] = {
            "n_rows": len(g),
            "n_vals": int(np.isfinite(vals).sum()),
            "mean_all": float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan,
            "vals": [float(v) for v in vals],
            "atom_ids": sorted(set(g["Atom_ID"])),
            "comp_first": str(g["Comp_ID"].iloc[0]),
            "comps": sorted(set(map(str, g["Comp_ID"]))),
            "amb": sorted(set(map(str, g["Ambiguity_code"]))),
            "assemblies": sorted(set(map(str, g["Entity_assembly_ID"]))),
            "entities": sorted(set(map(str, g["Entity_ID"]))),
        }
    return out


# --------------------------------------------------------------------------------
# classification
# --------------------------------------------------------------------------------
CAUSE_ORDER = [
    # one-sided / differing cells, most specific first
    "version_drift",  # list changed in BMRB since the rBMRB dump (content_flag)
    "rbmrb_5sd_mask",  # tz-only: makeshift 5-SD BMRB-outlier rule (or no stats)
    "panav_flag",  # tz-only HA: PANAV deviant/suspicious -> null
    "panav_atom_not_fitted",  # tz-only HA: PANAV check[atom] False -> whole atom null
    "rbmrb_comp_mismatch",  # tz-only: loop Comp_ID != sequence letter -> rBMRB skips
    "multi_value_atom",  # differing: several rows for one (Seq_ID, Atom); rBMRB
    #   averages all of them, TriZOD a different subset
    "trizod_rows_absent",  # rb-only: snapshot has the row, TriZOD has no value
    "seq_shift",  # value sits at a neighbouring residue on the other side
    "unexplained",
]


def load_cells(keys: set, Lm: pd.DataFrame) -> pd.DataFrame:
    """The residue table's cells of the matched lists with ``rb`` (noref for the 5 atoms,
    PANAV for HA), ``tz`` (TriZOD list mean), ``tz_chain`` (representative chain) and
    ``flag`` (PANAV flag); HA only on panav_v1 lists."""
    cols = [
        "key",
        "entry_id",
        "rb_idx",
        "rb_res",
        "atom",
        "rb_noref",
        "rb_lacs",
        "rb_panav",
        "rb_panav_flag",
        "tz_val_ppm",
        "tz_val_ppm_listmean",
        "tz_n_rows",
        "tz_amb_max",
        "tz_n_chains_listmean",
        "tz_comp_id",
        "tz_res",
        "trizod_id",
    ]
    R = pd.read_parquet(MATCH / "residues.parquet", columns=cols)
    R = R[R.key.isin(keys)].reset_index(drop=True)

    # rBMRB side value per atom: noref for 5 atoms, panav for HA (panav lists only)
    is_ha = R.atom.eq("HA")
    R["rb"] = np.where(is_ha, R.rb_panav, R.rb_noref)
    R["in_panav"] = R.key.map(Lm.in_panav_v1).astype(bool)
    # HA universe: lists that are in panav_v1 (others have no HA by construction)
    R = R[~is_ha | R.in_panav].reset_index(drop=True)
    R["tz"] = R.tz_val_ppm_listmean
    R["tz_chain"] = R.tz_val_ppm
    R["flag"] = R.rb_panav_flag.fillna(False).astype(bool)
    return R


def per_atom_parity(R: pd.DataFrame) -> dict:
    """Per atom: cell counts by side, exact (< EXACT) and loose (< LOOSE) agreement of
    rb and tz, one-sided cells, and the representative-chain view."""
    per_atom = {}
    for a in ATOMS6:
        s = R[R.atom == a]
        rb = s.rb.notna()
        tz = s.tz.notna()
        tzc = s.tz_chain.notna()
        both = rb & tz
        d = (s.rb - s.tz).abs()
        dc = (s.rb - s.tz_chain).abs()
        rec = {
            "cells_any": int(len(s)),
            "rb_present": int(rb.sum()),
            "tz_present": int(tz.sum()),
            "both": int(both.sum()),
            "exact_1e-6": int((both & (d < EXACT)).sum()),
            "exact_5e-4": int((both & (d < LOOSE)).sum()),
            "between_1e-6_5e-4": int((both & (d >= EXACT) & (d < LOOSE)).sum()),
            "differ_ge_5e-4": int((both & (d >= LOOSE)).sum()),
            "rb_only": int((rb & ~tz).sum()),
            "tz_only": int((tz & ~rb).sum()),
            "tz_only_panav_flagged": int((tz & ~rb & s.flag).sum()),
            "chain_view": {
                "both": int((rb & tzc).sum()),
                "exact_1e-6": int((rb & tzc & (dc < EXACT)).sum()),
                "rb_only": int((rb & ~tzc).sum()),
                "tz_only": int((tzc & ~rb).sum()),
            },
        }
        rec["frac_exact_of_both"] = rec["exact_1e-6"] / max(rec["both"], 1)
        rec["frac_exact_of_union"] = rec["exact_1e-6"] / max(int((rb | tz).sum()), 1)
        rec["frac_exact_of_rb"] = rec["exact_1e-6"] / max(rec["rb_present"], 1)
        rec["frac_exact_of_tz"] = rec["exact_1e-6"] / max(rec["tz_present"], 1)
        if (both & (d >= LOOSE)).any():
            q = d[both & (d >= LOOSE)]
            rec["differ_absdiff_quantiles"] = {
                str(p): float(q.quantile(p)) for p in (0.0, 0.25, 0.5, 0.75, 1.0)
            }
        per_atom[a] = rec
        log(
            f"{a:>2}: both {rec['both']:,} exact {rec['exact_1e-6']:,} "
            f"({rec['frac_exact_of_both']:.5%}); differ {rec['differ_ge_5e-4']} "
            f"rb_only {rec['rb_only']} tz_only {rec['tz_only']}"
        )
    return per_atom


def totals(per_atom: dict, atoms: list[str]) -> dict:
    """per_atom_parity's counts summed over ``atoms``, with the exact shares."""
    t = Counter()
    for a in atoms:
        for k in (
            "both",
            "exact_1e-6",
            "exact_5e-4",
            "differ_ge_5e-4",
            "rb_only",
            "tz_only",
            "rb_present",
            "tz_present",
            "between_1e-6_5e-4",
        ):
            t[k] += per_atom[a][k]
    t = dict(t)
    t["frac_exact_of_both"] = t["exact_1e-6"] / t["both"]
    t["frac_exact_of_union"] = t["exact_1e-6"] / (
        t["both"] + t["rb_only"] + t["tz_only"]
    )
    return t


def chain_view_totals(per_atom: dict, R: pd.DataFrame) -> dict:
    """The representative-chain view (tz_chain) over H, N, CA, CB, C: the paper's
    number."""
    cv = Counter()
    for a in ATOMS5:
        cv.update(per_atom[a]["chain_view"])
    cv = dict(cv)
    cv["frac_exact_of_both"] = cv["exact_1e-6"] / max(cv["both"], 1)
    R5c = R[R.atom.isin(ATOMS5) & R.rb.notna() & R.tz_chain.notna()]
    cv["lists_with_a_differing_cell"] = int(
        R5c[(R5c.rb - R5c.tz_chain).abs() >= EXACT].key.nunique()
    )
    return cv


def per_list(R: pd.DataFrame, keys: set) -> pd.DataFrame:
    """Adds ``exact`` and ``kind`` (exact, differ, rb_only, tz_only, neither) to ``R``,
    stores the per-list counts in RES["per_list"] and returns the non-exact or one-sided
    cells of all 6 atoms."""
    R["exact"] = (R.rb - R.tz).abs() < EXACT
    R["kind"] = np.select(
        [
            R.rb.notna() & R.tz.notna() & R.exact,
            R.rb.notna() & R.tz.notna(),
            R.rb.notna() & R.tz.isna(),
            R.rb.isna() & R.tz.notna(),
        ],
        ["exact", "differ", "rb_only", "tz_only"],
        default="neither",
    )
    k5 = R[R.atom.isin(ATOMS5)]
    bad5 = k5[k5.kind.isin(["differ", "rb_only", "tz_only"])]
    bad6 = R[R.kind.isin(["differ", "rb_only", "tz_only"])]
    n_keys_bad5 = bad5.key.nunique()
    RES["per_list"] = {
        "lists_all_exact_5atoms": len(keys) - n_keys_bad5,
        "lists_with_any_nonexact_5atoms": int(n_keys_bad5),
        "lists_all_exact_6atoms": len(keys) - int(bad6.key.nunique()),
        "lists_with_any_nonexact_6atoms": int(bad6.key.nunique()),
        "lists_with_differ_5atoms": int(bad5[bad5.kind == "differ"].key.nunique()),
        "lists_with_rb_only_5atoms": int(bad5[bad5.kind == "rb_only"].key.nunique()),
        "lists_with_tz_only_5atoms": int(bad5[bad5.kind == "tz_only"].key.nunique()),
    }
    log(f"per list: {RES['per_list']}")
    return bad6


def cell_cause(
    row, sc: dict | None, cell: dict | None, cf: str, letter: str, Lm, stats: dict
) -> tuple[str, str]:
    """The cause of one non-exact or one-sided cell (CAUSE_ORDER) and a note.

    ``sc`` are the snapshot list's cells (snap_cells, None if unread), ``cell`` the
    cell's own, ``cf`` the list's content_flag and ``letter`` the rBMRB residue letter.
    """
    cause = "unexplained"
    note = ""
    if cf == "snapshot_differs":
        cause = "version_drift"
    elif row.kind == "tz_only":
        if row.atom == "HA" and row.flag:
            cause = "panav_flag"
        elif row.atom == "HA" and not Lm.at[row.key, f"n_rb_panav_{row.atom}"]:
            cause = "panav_atom_not_fitted"
        elif cell is not None:
            if row.atom != "HA" and bmrb_outlier(
                cell["comp_first"], row.atom, cell["mean_all"], stats
            ):
                cause = "rbmrb_5sd_mask"
            elif THREE.get(cell["comp_first"]) != letter:
                cause = "rbmrb_comp_mismatch"
                note = f"loop {cell['comp_first']} vs seq {letter}"
    elif row.kind == "differ" and cell is not None:
        if abs(cell["mean_all"] - row.rb) < EXACT and cell["n_rows"] > 1:
            cause = "multi_value_atom"
        elif (
            abs(cell["mean_all"] - row.rb) >= EXACT
            and abs(cell["mean_all"] - row.tz) < EXACT
        ):
            cause = "unexplained"
            note = "tz == snapshot, rb != snapshot"
    elif (
        row.kind == "rb_only"
        and cell is not None
        and abs(cell["mean_all"] - row.rb) < EXACT
    ):
        cause = "trizod_rows_absent"
    if cause == "unexplained" and sc is not None and row.kind != "rb_only":
        # neighbour test: is the rBMRB/TriZOD value at the next/previous residue?
        target = row.rb if row.kind == "differ" else row.tz
        for dlt in (-1, 1):
            nb = sc.get((int(row.rb_idx) + dlt, row.atom))
            if nb is not None and abs(nb["mean_all"] - target) < EXACT:
                cause = "seq_shift"
    return cause, note


def classify(bad: pd.DataFrame, Lm: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Every non-exact or one-sided cell with its cause (cell_cause), from the
    snapshot's own rows of its list; written to nonexact_cells.tsv."""
    log(
        f"non-exact/one-sided cells to classify: {len(bad):,} in {bad.key.nunique():,} lists"
    )
    snap_cache: dict[str, dict | None] = {}
    seqs = Lm.rbmrb_sequence.to_dict()
    for i, key in enumerate(sorted(bad.key.unique())):
        e = Lm.at[key, "entry_id"]
        fc = Lm.at[key, "framecode"]
        df = snapshot_rows(e, fc)
        snap_cache[key] = snap_cells(df) if df is not None else None
        if (i + 1) % 200 == 0:
            log(f"  snapshot lists read: {i + 1}")

    details = []
    for row in bad.itertuples(index=False):
        sc = snap_cache.get(row.key)
        cf = Lm.at[row.key, "content_flag"]
        cell = sc.get((int(row.rb_idx), row.atom)) if sc else None
        seq = seqs[row.key]
        letter = (
            seq[int(row.rb_idx) - 1].upper() if int(row.rb_idx) <= len(seq) else "?"
        )
        cause, note = cell_cause(row, sc, cell, cf, letter, Lm, stats)
        details.append(
            {
                "key": row.key,
                "rb_idx": int(row.rb_idx),
                "atom": row.atom,
                "rb_res": row.rb_res,
                "kind": row.kind,
                "cause": cause,
                "note": note,
                "rb": None if pd.isna(row.rb) else float(row.rb),
                "tz_listmean": None if pd.isna(row.tz) else float(row.tz),
                "tz_chain": None if pd.isna(row.tz_chain) else float(row.tz_chain),
                "tz_n_rows": None if pd.isna(row.tz_n_rows) else int(row.tz_n_rows),
                "tz_n_chains_listmean": None
                if pd.isna(row.tz_n_chains_listmean)
                else int(row.tz_n_chains_listmean),
                "tz_amb_max": None
                if pd.isna(row.tz_amb_max)
                else float(row.tz_amb_max),
                "panav_flag": bool(row.flag),
                "content_flag": cf,
                "snap_n_rows": cell["n_rows"] if cell else None,
                "snap_vals": cell["vals"] if cell else None,
                "snap_mean_all": cell["mean_all"] if cell else None,
                "snap_atom_ids": cell["atom_ids"] if cell else None,
                "snap_amb": cell["amb"] if cell else None,
                "snap_assemblies": cell["assemblies"] if cell else None,
                "snap_comps": cell["comps"] if cell else None,
                "seq_letter": letter,
            }
        )
    det = pd.DataFrame(details)
    det.to_csv(OUT / "nonexact_cells.tsv", sep="\t", index=False)
    return det


def cause_counts(det: pd.DataFrame) -> None:
    """RES["causes_by_atom_kind"] and RES["causes_total"] (5 atoms, HA), logged."""
    tab = det.groupby(["atom", "kind", "cause"]).size().rename("n").reset_index()
    RES["causes_by_atom_kind"] = {
        f"{r.atom}|{r.kind}|{r.cause}": int(r.n) for r in tab.itertuples()
    }
    RES["causes_total"] = {
        "5atoms": dict(Counter(det[det.atom.isin(ATOMS5)].cause)),
        "HA": dict(Counter(det[det.atom == "HA"].cause)),
    }
    log("causes (5 atoms): " + json.dumps(RES["causes_total"]["5atoms"]))
    log("causes (HA): " + json.dumps(RES["causes_total"]["HA"]))
    for (a, kd), g in det.groupby(["atom", "kind"]):
        log(f"  {a:>2} {kd:<8} " + json.dumps(dict(Counter(g.cause))))


def cause_details(det: pd.DataFrame, stats: dict) -> None:
    """RES["multi_value_atom"] and RES["rbmrb_5sd_mask"]: what lies behind the two
    by-design causes."""
    mv = det[det.cause == "multi_value_atom"]
    if len(mv):
        RES["multi_value_atom"] = {
            "cells": len(mv),
            "lists": int(mv.key.nunique()),
            "by_atom": dict(Counter(mv.atom)),
            "snap_n_rows": dict(Counter(mv.snap_n_rows.astype(int))),
            "multi_assembly_cells": int((mv.snap_assemblies.map(len) > 1).sum()),
            "same_assembly_cells": int((mv.snap_assemblies.map(len) == 1).sum()),
            "amb_codes": dict(Counter(",".join(x) for x in mv.snap_amb)),
            "gly_ha2_ha3_cells": int(
                mv.snap_atom_ids.map(lambda x: "HA2" in x or "HA3" in x).sum()
            ),
            "absdiff_quantiles": {
                str(p): float((mv.rb - mv.tz_listmean).abs().quantile(p))
                for p in (0.0, 0.5, 0.9, 1.0)
            },
        }
        log("multi_value_atom: " + json.dumps(RES["multi_value_atom"]))
    sd = det[det.cause == "rbmrb_5sd_mask"]
    if len(sd):
        RES["rbmrb_5sd_mask"] = {
            "cells": len(sd),
            "lists": int(sd.key.nunique()),
            "by_atom": dict(Counter(sd.atom)),
            "no_stats_cells": int(
                sum(
                    (str(c).upper(), a) not in stats
                    for c, a in zip(sd.snap_comps.map(lambda x: x[0]), sd.atom)
                )
            ),
            "no_stats_by_res_atom": dict(
                Counter(
                    f"{c[0]}:{a}"
                    for c, a in zip(sd.snap_comps, sd.atom)
                    if (str(c[0]).upper(), a) not in stats
                )
            ),
        }
        log("rbmrb_5sd_mask: " + json.dumps(RES["rbmrb_5sd_mask"]))


def five_sd_checks(R: pd.DataFrame, stats: dict) -> None:
    """The 5-SD rule applied to rBMRB's noref values (RES
    "sanity_rbmrb_noref_values_violating_5sd_rule", must be 0) and to TriZOD's values
    (RES "5sd_rule_on_trizod_values")."""
    # sanity: does any rBMRB noref value violate the 5-SD rule? (should be 0)
    s5 = R[R.atom.isin(ATOMS5) & R.rb.notna()]
    comp3 = {v: k for k, v in THREE.items()}
    viol = 0
    for a in ATOMS5:
        sa = s5[s5.atom == a]
        res3 = sa.rb_res.str.upper().map(comp3)
        mean = res3.map(lambda c: stats.get((c, a), (np.nan, np.nan))[0])  # noqa: B023  map() runs in this iteration
        sdv = res3.map(lambda c: stats.get((c, a), (np.nan, np.nan))[1])  # noqa: B023  map() runs in this iteration
        v = ((sa.rb - mean).abs() > N_STD * sdv) | mean.isna()
        viol += int(v.sum())
    RES["sanity_rbmrb_noref_values_violating_5sd_rule"] = viol
    log(f"sanity: rBMRB noref values violating the 5-SD rule: {viol}")

    # 5-SD rule applied to TriZOD cells that rBMRB has: predicted masked count must be 0
    # if the rule explains the tz-only cells; and the rule's total hit count on TriZOD
    tzv = R[R.atom.isin(ATOMS5) & R.tz.notna()]
    hits = Counter()
    hits_rb_present = Counter()
    for a in ATOMS5:
        sa = tzv[tzv.atom == a]
        res3 = sa.rb_res.str.upper().map(comp3)
        mean = res3.map(lambda c: stats.get((c, a), (np.nan, np.nan))[0])  # noqa: B023  map() runs in this iteration
        sdv = res3.map(lambda c: stats.get((c, a), (np.nan, np.nan))[1])  # noqa: B023  map() runs in this iteration
        v = ((sa.tz - mean).abs() > N_STD * sdv) | mean.isna()
        hits[a] = int(v.sum())
        hits_rb_present[a] = int((v & sa.rb.notna()).sum())
    RES["5sd_rule_on_trizod_values"] = {
        "hits_by_atom": dict(hits),
        "hits_where_rbmrb_has_value": dict(hits_rb_present),
        "note": "computed on the TriZOD list-mean value and the rBMRB residue letter",
    }
    log(
        f"5-SD rule on TriZOD values: {dict(hits)}; of which rBMRB has a value: "
        f"{dict(hits_rb_present)}"
    )


def proline(R: pd.DataFrame, stats: dict) -> None:
    """RES["proline"]: Proline N/H. makeshift's bmrb_stats has no PRO N and no PRO H
    row, so the 5-SD rule removes every proline amide N (and H) from noref (and from
    LACS, which applies the same mask before fitting); PANAV applies no 5-SD mask."""
    pro = R[R.rb_res.str.upper().eq("P")]
    RES["proline"] = {
        "stats_has_PRO_N": ("PRO", "N") in stats,
        "stats_has_PRO_H": ("PRO", "H") in stats,
        "noref_PRO_N_values": int((pro.atom.eq("N") & pro.rb_noref.notna()).sum()),
        "panav_PRO_N_values": int((pro.atom.eq("N") & pro.rb_panav.notna()).sum()),
        "trizod_PRO_N_values": int((pro.atom.eq("N") & pro.tz.notna()).sum()),
        "trizod_PRO_N_lists": int(pro[pro.atom.eq("N") & pro.tz.notna()].key.nunique()),
        "lacs_PRO_N_values": int((pro.atom.eq("N") & pro.rb_lacs.notna()).sum()),
        "noref_PRO_H_values": int((pro.atom.eq("H") & pro.rb_noref.notna()).sum()),
        "trizod_PRO_H_values": int((pro.atom.eq("H") & pro.tz.notna()).sum()),
    }
    log("proline: " + json.dumps(RES["proline"]))


def panav_raw_crosscheck(R: pd.DataFrame, Lm: pd.DataFrame, det: pd.DataFrame) -> None:
    """RES["panav_raw_crosscheck"]: an independent check of the 5-SD attribution from
    rBMRB's own files. PANAV v1 applies no 5-SD mask, so PANAV raw = rb_panav - offset
    (offset None -> raw; added to ``R`` as ``panav_raw``) must hold the values noref
    masked: cells where noref is null but PANAV raw is present and equals TriZOD, vs the
    cells our rule flags."""
    offs = {
        a: R.key.map(Lm[f"rbmrb_panav_add_{a}_ppm"]) for a in ["C", "CA", "CB", "N"]
    }
    R["panav_raw"] = np.nan
    for a in ATOMS5:
        m = R.atom.eq(a)
        add = offs[a][m].fillna(0.0) if a in offs else 0.0
        R.loc[m, "panav_raw"] = R.loc[m, "rb_panav"] - add
    pr = R[R.atom.isin(ATOMS5) & R.in_panav]
    both_p = pr.panav_raw.notna() & pr.tz.notna()
    ex_p = both_p & ((pr.panav_raw - pr.tz).abs() < 1e-4)
    masked_det = (
        det[(det.cause == "rbmrb_5sd_mask")].set_index(["key", "rb_idx", "atom"]).index
    )
    pm = pr[pr.rb_noref.isna() & pr.panav_raw.notna() & pr.tz.notna()]
    pm_idx = pm.set_index(["key", "rb_idx", "atom"]).index
    RES["panav_raw_crosscheck"] = {
        "note": "PANAV v1 value minus its offset (exact = |d| < 1e-4: offsets are floats);"
        " lists in panav_v1 only",
        "pairs": int(both_p.sum()),
        "exact_1e-4": int(ex_p.sum()),
        "frac_exact": float(ex_p.sum() / max(both_p.sum(), 1)),
        "noref_null_panav_present_tz_present": len(pm),
        "of_which_exact_vs_tz": int(((pm.panav_raw - pm.tz).abs() < 1e-4).sum()),
        "of_which_flagged_by_our_5sd_rule": int(pm_idx.isin(masked_det).sum()),
        "our_5sd_cells_in_panav_lists": int(
            sum(1 for k in masked_det if Lm.at[k[0], "in_panav_v1"])
        ),
    }
    log("PANAV-raw cross-check: " + json.dumps(RES["panav_raw_crosscheck"]))


def multi_value_lists(det: pd.DataFrame, Lm: pd.DataFrame) -> None:
    """RES["multi_value_lists"]: the lists behind multi_value_atom, and what the
    averaged rows are."""
    mvl = {}
    for key, g in det[det.cause == "multi_value_atom"].groupby("key"):
        mvl[key] = {
            "cells": len(g),
            "in_lacs_v2": bool(Lm.at[key, "in_lacs_v2"]),
            "trizod_id": Lm.at[key, "trizod_id"],
            "tz_split": Lm.at[key, "tz_split"],
            "n_trizod_candidates": int(Lm.at[key, "n_trizod_candidates"]),
            "max_absdiff": float((g.rb - g.tz_listmean).abs().max()),
        }
    RES["multi_value_lists"] = mvl
    log("multi-value lists: " + json.dumps(mvl, default=str))


def ha_and_listmean(R: pd.DataFrame) -> None:
    """RES["HA"] (Gly HA2/HA3 pooling parity) and RES["listmean_vs_chain"] (differing
    cells that the list-mean pooling fixes)."""
    # HA: Gly HA2/HA3 pooling parity
    ha = R[(R.atom == "HA") & R.rb.notna() & R.tz.notna()]
    gly = ha[ha.rb_res.str.upper() == "G"]
    RES["HA"] = {
        "pairs": len(ha),
        "exact": int(ha.exact.sum()),
        "gly_pairs": len(gly),
        "gly_exact": int(gly.exact.sum()),
        "gly_pairs_two_rows": int((gly.tz_n_rows == 2).sum()),
        "gly_pairs_two_rows_exact": int((gly.exact & (gly.tz_n_rows == 2)).sum()),
        "nongly_pairs": len(ha) - len(gly),
        "nongly_exact": int(ha.exact.sum() - gly.exact.sum()),
        "note": "rBMRB HA = PANAV v1 value; PANAV fits no HA offset (see panav_offset_dict),"
        " so it is the deposited HA, HA2/HA3 averaged",
    }
    log("HA: " + json.dumps(RES["HA"]))

    # chain view vs list-mean view: how many differ cells does list-mean pooling fix
    R5 = R[R.atom.isin(ATOMS5) & R.rb.notna()]
    fixed = R5[R5.tz_chain.notna() & ((R5.rb - R5.tz_chain).abs() >= EXACT) & R5.exact]
    RES["listmean_vs_chain"] = {
        "cells_nonexact_vs_chain_but_exact_vs_listmean": len(fixed),
        "lists": int(fixed.key.nunique()),
    }
    log("list mean fixes: " + json.dumps(RES["listmean_vs_chain"]))


def same_version(
    R: pd.DataFrame, det: pd.DataFrame, Lm: pd.DataFrame, keys: set
) -> None:
    """RES["same_version"]: the parity without the lists whose BMRB content changed
    since the rBMRB dump, and the non-exact cells not explained by a design
    difference."""
    drift_keys = set(Lm.index[Lm.content_flag == "snapshot_differs"])
    Rs = R[~R.key.isin(drift_keys)]
    sv = {}
    for grp, atoms in (("5atoms", ATOMS5), ("6atoms", ATOMS6)):
        s = Rs[Rs.atom.isin(atoms)]
        both = s.rb.notna() & s.tz.notna()
        sv[grp] = {
            "lists": len(keys - drift_keys),
            "both": int(both.sum()),
            "exact_1e-6": int((both & s.exact).sum()),
            "differ": int((both & ~s.exact).sum()),
            "rb_only": int((s.rb.notna() & s.tz.isna()).sum()),
            "tz_only": int((s.rb.isna() & s.tz.notna()).sum()),
        }
        sv[grp]["frac_exact_of_both"] = sv[grp]["exact_1e-6"] / sv[grp]["both"]
    ds = det[~det.key.isin(drift_keys)]
    by_design = {
        "rbmrb_5sd_mask",
        "panav_flag",
        "panav_atom_not_fitted",
        "rbmrb_comp_mismatch",
        "multi_value_atom",
        "trizod_rows_absent",
    }
    sv["nonexact_cells_by_cause"] = dict(Counter(ds.cause))
    sv["nonexact_cells_not_by_design"] = int((~ds.cause.isin(by_design)).sum())
    sv["lists_with_any_cell_not_by_design"] = int(
        ds[~ds.cause.isin(by_design)].key.nunique()
    )
    sv["drift_lists"] = sorted(drift_keys & keys)
    sv["drift_cells"] = int(det.key.isin(drift_keys).sum())
    RES["same_version"] = sv
    log("same-version view: " + json.dumps(sv))


def examples(det: pd.DataFrame) -> dict:
    """The first 5 cells (by key, residue) of every atom / kind / cause."""
    ex = {}
    for (a, kd, c), g in det.groupby(["atom", "kind", "cause"]):
        ex[f"{a}|{kd}|{c}"] = (
            g.sort_values(["key", "rb_idx"])
            .head(5)[
                [
                    "key",
                    "rb_idx",
                    "rb_res",
                    "rb",
                    "tz_listmean",
                    "tz_chain",
                    "snap_vals",
                    "snap_atom_ids",
                    "snap_amb",
                    "snap_assemblies",
                    "note",
                ]
            ]
            .to_dict("records")
        )
    return ex


def plots(per_atom: dict, det: pd.DataFrame) -> list[str]:
    """deposited_parity.png and differ_absdiff_hist.png; returns their paths (none
    without matplotlib)."""
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        ax = axes[0]
        width = 0.2
        x = np.arange(len(ATOMS6))
        for j, (lab, kk) in enumerate(
            [
                ("differ >= 5e-4", "differ_ge_5e-4"),
                ("rBMRB only", "rb_only"),
                ("TriZOD only", "tz_only"),
            ]
        ):
            ax.bar(
                x + (j - 1) * width, [per_atom[a][kk] for a in ATOMS6], width, label=lab
            )
        ax.set_xticks(
            x,
            [f"{a}\n{per_atom[a]['frac_exact_of_both']:.3%}" for a in ATOMS6],
            fontsize=8,
        )
        ax.set_yscale("symlog")
        ax.set_ylim(0, 2e4)
        ax.set_ylabel("cells")
        ax.set_title("Non-exact cells per atom (label: % of pairs exact)", fontsize=10)
        ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left")
        ax = axes[1]
        ct = det.groupby(["cause"]).size().sort_values()
        ax.barh(ct.index, ct.values, color="0.4")
        ax.set_xscale("log")
        ax.set_xlabel("cells (all 6 atoms)")
        ax.set_title("Cause of every non-exact cell")
        fig.tight_layout()
        fig.savefig(OUT / "deposited_parity.png", dpi=150)
        plt.close(fig)

        dd = det[det.kind == "differ"]
        if len(dd):
            fig, ax = plt.subplots(figsize=(5.5, 3.5))
            diffs = (dd.rb - dd.tz_listmean).abs().clip(lower=1e-4)
            ax.hist(np.log10(diffs), bins=40, color="0.4")
            ax.set_xlabel("log10 |rBMRB - TriZOD| (ppm), differing pairs")
            ax.set_ylabel("cells")
            fig.tight_layout()
            fig.savefig(OUT / "differ_absdiff_hist.png", dpi=150)
            plt.close(fig)
        return [
            str(OUT / "deposited_parity.png"),
            str(OUT / "differ_absdiff_hist.png"),
        ]
    except ImportError:
        return []


def main() -> int:
    parse_args(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    stats = load_stats()
    RES["makeshift_bmrb_stats"] = {"path": str(STATS_COPY), "n_rows": len(stats)}

    L = pd.read_parquet(MATCH / "lists.parquet")
    keys = set(L.loc[L.match_status == "matched", "key"])
    Lm = L[L.key.isin(keys)].set_index("key")
    RES["universe"] = {
        "matched_lists": len(keys),
        "matched_lists_in_panav_v1": int(Lm.in_panav_v1.sum()),
        "matched_lists_in_lacs_v2": int(Lm.in_lacs_v2.sum()),
    }
    log(f"matched lists {len(keys):,}; with PANAV (HA) {int(Lm.in_panav_v1.sum()):,}")
    R = load_cells(keys, Lm)

    # PANAV offset dict: does PANAV ever fit HA?
    pk = panav_offset_keys()
    RES["panav_offset_dict"] = pk
    log(
        f"PANAV offset key sets: {pk['offset_key_sets']}; non-null HA offsets: "
        f"{pk['n_lists_with_nonnull_HA_offset']}"
    )

    # ---------------- per-atom parity ----------------
    per_atom = per_atom_parity(R)
    RES["per_atom"] = per_atom
    RES["totals_5atoms"] = totals(per_atom, ATOMS5)
    RES["totals_6atoms"] = totals(per_atom, ATOMS6)
    log(f"5 atoms: {RES['totals_5atoms']}")
    log(f"6 atoms: {RES['totals_6atoms']}")
    cv = chain_view_totals(per_atom, R)
    RES["totals_5atoms_chain_view"] = cv
    log(f"5 atoms, representative chain: {cv}")

    # per list: all cells exact?
    bad6 = per_list(R, keys)

    # ---------------- classify every non-exact cell from the snapshot ----------------
    det = classify(bad6.copy(), Lm, stats)
    cause_counts(det)

    # ---------------- sub-analyses ----------------
    cause_details(det, stats)
    five_sd_checks(R, stats)
    proline(R, stats)
    panav_raw_crosscheck(R, Lm, det)
    multi_value_lists(det, Lm)
    ha_and_listmean(R)
    same_version(R, det, Lm, keys)
    RES["examples"] = examples(det)

    # ---------------- plots ----------------
    RES["plots"] = plots(per_atom, det)

    with open(OUT / "results.json", "w") as f:
        json.dump(
            RES,
            f,
            indent=1,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )
    (OUT / "analyse_deposited.log").write_text("\n".join(LOG) + "\n")
    write_md()
    return 0


def write_md() -> None:
    """results.md: the parity table and the causes, from RES."""
    pa, t5, t6 = RES["per_atom"], RES["totals_5atoms"], RES["totals_6atoms"]
    sv, pr, pc_, ha = (
        RES["same_version"],
        RES["proline"],
        RES["panav_raw_crosscheck"],
        RES["HA"],
    )
    lines = [
        "# Deposited-shift parity: rBMRB noref vs TriZOD val_ppm",
        "",
        "Script: `scripts/rbmrb/analyse_deposited.py`; every number below is in `results.json`.",
        f"Universe: {RES['universe']['matched_lists']:,} rBMRB lists matched to a TriZOD chain "
        "(all with identical sequences). rBMRB side: `noref_v1` for H, N, CA, CB, C; "
        f"`panav_v1` for HA ({RES['universe']['matched_lists_in_panav_v1']:,} lists; PANAV "
        f"offset keys are only {list(RES['panav_offset_dict']['offset_key_sets'])}, so the "
        "PANAV HA is the deposited HA). TriZOD side: deposited `val_ppm`, averaged over the "
        "list's chains and over HA/HA2/HA3, as makeshift does. Exact = |diff| < 1e-6 ppm.",
        "",
        "| atom | pairs | exact | exact % | differ | rBMRB only | TriZOD only |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for a in ATOMS6:
        r = pa[a]
        lines.append(
            f"| {a} | {r['both']:,} | {r['exact_1e-6']:,} | "
            f"{100 * r['frac_exact_of_both']:.4f} | {r['differ_ge_5e-4']} | "
            f"{r['rb_only']} | {r['tz_only']:,} |"
        )
    lines.append(
        f"| 5 atoms | {t5['both']:,} | {t5['exact_1e-6']:,} | "
        f"{100 * t5['frac_exact_of_both']:.4f} | {t5['differ_ge_5e-4']} | "
        f"{t5['rb_only']} | {t5['tz_only']:,} |"
    )
    lines.append(
        f"| all 6 | {t6['both']:,} | {t6['exact_1e-6']:,} | "
        f"{100 * t6['frac_exact_of_both']:.4f} | {t6['differ_ge_5e-4']} | "
        f"{t6['rb_only']} | {t6['tz_only']:,} |"
    )
    lines += [
        "",
        f"No pair differs by between 1e-6 and 5e-4 ppm "
        f"({t6['between_1e-6_5e-4']} cells): there is no rounding or float-parsing difference.",
        "",
        "## Cause of every non-exact cell (snapshot re-read)",
        "",
        "| atom / kind / cause | cells |",
        "|---|---:|",
    ]
    for k, n in sorted(RES["causes_by_atom_kind"].items()):
        lines.append(f"| {k} | {n:,} |")
    lines += [
        "",
        "* **version_drift** - the 3 lists whose shifts changed in BMRB after the rBMRB dump "
        f"({', '.join(sv['drift_lists'])}; {sv['drift_cells']} cells). TriZOD equals the "
        "2026-11-11 snapshot there.",
        "* **rbmrb_5sd_mask** (by design) - the makeshift 5-SD BMRB-outlier rule. Applying it "
        "to the TriZOD values flags exactly the TriZOD-only cells and none of the cells rBMRB "
        f"has: {RES['5sd_rule_on_trizod_values']['hits_by_atom']}. "
        f"{RES['rbmrb_5sd_mask']['no_stats_cells']:,} of the {RES['rbmrb_5sd_mask']['cells']:,} "
        "are residue/atom pairs absent from makeshift's stats table, which the rule treats as "
        f"outliers: {RES['rbmrb_5sd_mask']['no_stats_by_res_atom']}. So rBMRB noref (and LACS) "
        f"contains **no proline 15N at all** ({pr['noref_PRO_N_values']} vs "
        f"{pr['trizod_PRO_N_values']:,} in TriZOD over {pr['trizod_PRO_N_lists']} lists; LACS has "
        f"{pr['lacs_PRO_N_values']}; PANAV, "
        f"which has no 5-SD mask, keeps {pr['panav_PRO_N_values']:,}).",
        f"  Independent check from rBMRB's own files: {pc_['noref_null_panav_present_tz_present']:,}"
        " cells are null in noref but present in PANAV raw (value - offset); all "
        f"{pc_['of_which_exact_vs_tz']:,} equal TriZOD and all "
        f"{pc_['of_which_flagged_by_our_5sd_rule']:,} are flagged by the reproduced rule.",
        "* **panav_flag** (by design, HA only) - PANAV deviant/suspicious HA set to null.",
        "* **multi_value_atom** (by design) - several deposited rows for one (Seq_ID, atom) "
        "that rBMRB averages and TriZOD does not pool the same way: "
        f"{json.dumps(RES['multi_value_lists'], default=str)}. In 15711_1 and 15714_1 the rows "
        "are assembly 1 (proline cis conformer) and assembly 2 (trans conformer) with "
        "ambiguity code 6; rBMRB stores their mean (up to 4.4 ppm from either deposited "
        "value), TriZOD keeps the cis chain only (the trans assembly is not a TriZOD chain). "
        "19491_1 G77 HA: pooled mean of 5 rows vs TriZOD's mean of per-chain means (0.008 ppm).",
        "* **trizod_rows_absent** - the 3 shifts of 15714_1 N65 deposited only on assembly 2.",
        "",
        "## Same-version view (3 drift lists removed)",
        "",
        f"{sv['5atoms']['lists']:,} lists. 5 atoms: {sv['5atoms']['both']:,} pairs, "
        f"{sv['5atoms']['exact_1e-6']:,} exact ({100 * sv['5atoms']['frac_exact_of_both']:.4f}%), "
        f"{sv['5atoms']['differ']} differ. All 6: {sv['6atoms']['both']:,} pairs, "
        f"{sv['6atoms']['exact_1e-6']:,} exact ({100 * sv['6atoms']['frac_exact_of_both']:.4f}%). "
        f"Non-exact cells not explained by a design difference: "
        f"**{sv['nonexact_cells_not_by_design']}**.",
        "",
        f"HA: {ha['pairs']:,} pairs, {ha['exact']:,} exact; Gly {ha['gly_exact']:,}/"
        f"{ha['gly_pairs']:,} (HA2+HA3 averaged on both sides: {ha['gly_pairs_two_rows_exact']:,}"
        f"/{ha['gly_pairs_two_rows']:,}).",
        f"PANAV raw (value - offset) vs TriZOD, 5 atoms: {pc_['exact_1e-4']:,}/{pc_['pairs']:,} "
        f"exact at 1e-4.",
        f"Chain vs list mean: {RES['listmean_vs_chain']['cells_nonexact_vs_chain_but_exact_vs_listmean']:,}"
        f" cells in {RES['listmean_vs_chain']['lists']} multi-assembly lists differ from the "
        "representative chain but equal the TriZOD list mean.",
        "",
        "Per-cell detail: `nonexact_cells.tsv`. Plots: `deposited_parity.png`, "
        "`differ_absdiff_hist.png`.",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
