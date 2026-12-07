#!/usr/bin/env python3
"""Coverage and filters: which rBMRB lists are in the TriZOD release, which TriZOD chains
are not in rBMRB, and why.

Run (code worktree root; serial, about 10 min the first time, then cached)::

    uv run --with pyarrow --with scipy --with matplotlib python scripts/rbmrb/analyse_coverage.py
    # --refresh re-parses the snapshot instead of reading the cached feature tables;
    # they are re-parsed anyway when the snapshot or the parsing code changed

Paths and release: ``rbmrb_common.py``.

Inputs (read-only)
------------------
* ``$RBMRB_OUT/match/lists.parquet`` (build_match.py): one row
  per rBMRB key ``<entry>_<k>`` with its snapshot ``st_id`` and the matched TriZOD chain.
* ``trizod_dataset.parquet`` of the release (``rbmrb_common.REL``).
* ``$RBMRB_OUT/match/residues.parquet`` (overlap residue counts).
* The 2026-11-11 BMRB snapshot (``data/raw/bmrb_entries_2026-11-11``), parsed with pynmrstar.

What it does
------------
1. **Re-implements the rBMRB filters** (curation/rBMRB/Screening_1.ipynb, Screening_2.ipynb,
   Screening_5_noref.ipynb; makeshift 0.2.0 @1bee3eb ``NMRStarEntry`` semantics, read, not
   run) on every snapshot entry, in the curation's order:

   entry level (Screening_1)
     1. multi_entity      more than one distinct ``_Entity.ID`` (every entity saveframe counts,
                          non-polymers such as ligands and metal ions included)
     2. no_polypeptide    no entity whose ``Polymer_type`` contains 'polypeptide'
     3. cs_read_fail      no ``_Atom_chem_shift`` loop, a missing column, or a non-integer
                          ``Seq_ID`` (makeshift's ``astype(int)`` raises)
     4. modified_residue  a shift row whose ``Comp_ID`` is not one of the 20 standard residues
     5. nonstd_sequence   a ``Polymer_seq_one_letter_code`` (newlines removed, as makeshift joins
                          the lines) with a character outside ACDEFGHIKLMNPQRSTVWY
     6. no_backbone       no shift row with Atom_ID H, N, CA, CB, C or HA*
     7. solid_state       'solid' in ``_Entry_experimental_methods`` Method/Subtype, else in the
                          first ``_Entry.Experimental_method_subtype``
     8. denatured         a sample (holding an entity) with a denaturant keyword in any
                          ``_Sample_component.Mol_common_name`` (makeshift
                          ``_DENATURANT_KEYWORDS``: urea, guanidin..., gdnhcl ...) or 'denatur' in
                          ``_Entity_assembly.Physical_state``
     9. too_long          a one-letter sequence longer than 500
   list level (Screening_2, one record per ``assigned_chemical_shifts`` saveframe, k-th in
   file order); pH and temperature from the list's ``Sample_condition_list_label`` ('.' only
   resolves when the entry has exactly one condition frame), ``Type.strip('*')`` == 'pH' /
   'temperature', units ignored, a 'K' suffix stripped
    10. ph_missing / ph_out          pH not parseable, or outside [4.5, 8.5]
    11. temp_missing / temp_out      temperature not parseable, or outside [293, 313]
   Screening_5 (noref)
    12. noref_empty      no H/N/CA/CB/C row in the list
    13. noref_mismatch   one of the 9 keys the notebook removes by name
   Afterwards rBMRB keeps 6,902 lists after PANAV, 6,268 after LACS, 6,123 after both (v2):
   those steps are not reproduced (the outcome is read from the JSON key sets).

2. **Dump date.** The dump's date is stated nowhere. Its lower bound is the latest
   first release date (earliest ``_Release.Date``, else ``_Entry.Original_release_date``) of any rBMRB entry; entries released after it are
   ``after_dump``. The reproduction is validated on the snapshot entries released no later
   than that date (confusion matrix vs the real noref_v1 key set; per-filter waterfall vs the
   counts in curation/README.md).

3. **TriZOD chains.** Each chain's list (entry_id, st_id) is placed in rBMRB (any matched
   key) or gets the first failing reason in the order above, after ``after_dump``. Also the
   non-exclusive flag combinations (UpSet-style), the breakdown by split / tier, and the
   disorder content (share of scored residues with G >= 0.35, cuts from the release
   metadata) on the overlap vs the rest, with 95 % intervals from a bootstrap over
   sequence groups (``sequence_group``: chains of one sequence move together).

Writes ``$RBMRB_OUT/coverage/``: results.json (every number),
results.md, chain_coverage.parquet, snapshot_entry_features.parquet,
snapshot_list_features.parquet, rbmrb_unmatched_lists.tsv and PNG diagnostics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rbmrb_common import (
    ALL_FILTERS,
    BASE,
    ENTRY_FILTERS,
    MATCH,
    REL,
    SNAP,
    cache_key,
    cached,
    code_digest,
    log,
    snapshot_digest,
    stamp,
)

OUT = BASE / "coverage"

STD3 = {
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
}
STD1 = set("ACDEFGHIKLMNPQRSTVWY")
# makeshift 0.2.0 makeshift/utils/constants.py
DENAT_KW = (
    "urea",
    "carbamide",
    "gdnhcl",
    "gdmhcl",
    "guanidinium chloride",
    "guanidine hydrochloride",
    "guanidinium hydrochloride",
    "guanidine hcl",
    "guanidin",
    "gdncl",
    "gdnscn",
    "guhcl",
    "gu-hcl",
)
NULL_MARKERS = (".", "?", "", "n/a", "na", "<na>", "nan", "none")
NB_NULL = {".", "", "none", "nan", "na", "n/a", "n.a"}  # Screening_2 _NULL_VALUES
KEEP_COLS = [
    "Entity_ID",
    "Seq_ID",
    "Auth_seq_ID",
    "Comp_ID",
    "Atom_ID",
    "Atom_type",
    "Val",
]
NOREF_MISMATCH = {
    "52649_1",
    "50824_1",
    "26648_1",
    "51689_1",
    "50825_1",
    "27587_1",
    "50826_1",
    "18265_1",
    "19825_1",
}  # Screening_5_noref cell 3

# README "Order and counts" (original run on the 16,991-entry dump)
README_COUNTS = {
    "dump_entries": 16991,
    "multi_entity": 4004,
    "no_polypeptide": 676,
    "cs_read_fail": 184,
    "modified_residue": 862,
    "nonstd_sequence": 616,
    "no_backbone": 211,
    "solid_state": 256,
    "denatured": 117,
    "too_long": 17,
    "entries_left": 10048,
    "lists": 10542,
    "ph": 1162,
    "temp": 1542,
    "stage2": 7838,
    "noref": 7758,
    "panav": 6902,
    "lacs": 6268,
    "v2": 6123,
}
TIERS = ["unfiltered", "tolerant", "moderate", "strict"]  # nested, strict is strictest
G_DIS, G_ORD, G_CONF = 0.35, 0.15, 0.70
# Screening_2 keeps a list whose pH is in [4.5, 8.5] and temperature in [293, 313] K
PH_MIN, PH_MAX = 4.5, 8.5
TEMP_MIN_K, TEMP_MAX_K = 293, 313
RBMRB_ENTRIES_WITHDRAWN = 5  # rBMRB entries no longer in the 2026-11-11 snapshot
BOOTSTRAP_SEED = 20261127  # disorder_stats' bootstrap over sequence groups
# the coverage categories in reporting order: in rBMRB, released after the dump, then the
# first rBMRB filter (coverage_reason)
COVERAGE_ORDER = (
    [
        "in_rbmrb_v2",
        "in_rbmrb_noref_lacs_dropped",
        "in_rbmrb_noref_panav_dropped",
        "in_rbmrb_noref_both_dropped",
        "after_dump",
    ]
    + ALL_FILTERS
    + ["unexplained_pred_pass"]
)


# --------------------------------------------------------------------------------------
# 1. snapshot features (pynmrstar)
# --------------------------------------------------------------------------------------
def _first(sf, tag):
    """The first value of ``tag`` in saveframe ``sf``, None if absent."""
    v = sf.get_tag(tag)
    return v[0] if v else None


def _isnull(v) -> bool:
    """True for None and the NMR-STAR null markers (NULL_MARKERS, quotes stripped)."""
    return v is None or str(v).strip().strip("'\"").lower() in NULL_MARKERS


def _num(v):
    """makeshift NMRStarEntry._num"""
    v = (v or "").strip().strip("'\"")
    if not v or v in (".", "?", "N/A"):
        return np.nan
    try:
        return float(v)
    except ValueError:
        return v


def _parse_ph(raw):
    """Screening_2's pH reading: a float, None when missing or not a number."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in NB_NULL:
        return None
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def _parse_temp(raw):
    """Screening_2's temperature reading: a float with any 'K' removed (units are
    otherwise ignored), None when missing or not a number."""
    if raw is None:
        return None
    s = str(raw).strip()
    if s.lower() in NB_NULL:
        return None
    if "k" in s.lower():
        s = s.lower().replace("k", "").strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return None


def _loop(sf, cat):
    """The first loop of category ``cat`` in saveframe ``sf``, None if absent."""
    for lp in sf.loops:
        if lp.category == cat:
            return lp
    return None


def _rows(lp, tags):
    """The loop's rows restricted to ``tags`` (case-insensitive), None for a missing
    tag."""
    have = {t.lower(): t for t in lp.tags}
    idx = [lp.tags.index(have[t.lower()]) if t.lower() in have else None for t in tags]
    out = []
    for row in lp.data:
        out.append([row[i] if i is not None else None for i in idx])
    return out


def entry_features(entry_id: str):
    """One snapshot entry through the rBMRB filters (step 1 of the module docstring).

    Returns the entry's record (release dates, entity and sequence features, every
    entry-level filter flag, ``parse_error``) and one record per assigned-shift list
    (``k``, ``st_id``, row counts, the list's pH and temperature as rBMRB reads them).
    """
    import pynmrstar

    path = SNAP / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    rec = {"entry_id": entry_id, "parse_error": None}
    lists = []
    try:
        e = pynmrstar.Entry.from_file(str(path))
    except Exception as ex:  # any parse failure is recorded in parse_error
        rec["parse_error"] = f"{type(ex).__name__}: {ex}"[:200]
        return rec, lists

    ei = e.get_saveframes_by_category("entry_information")
    rec["original_release_date"] = (
        _first(ei[0], "Original_release_date") if ei else None
    )
    rec["submission_date"] = _first(ei[0], "Submission_date") if ei else None
    rel = []
    for sf in ei:
        lp = _loop(sf, "_Release")
        if lp is not None:
            rel += [r[0] for r in _rows(lp, ["Date"]) if r[0]]
    rel = [d for d in rel if not _isnull(d)]
    rec["last_release_date"] = max(rel) if rel else None
    # first public release: the earliest _Release.Date, else Original_release_date
    ord_ = rec["original_release_date"]
    rec["first_release_date"] = min(rel) if rel else (None if _isnull(ord_) else ord_)

    # entities (makeshift sequences(): every entity saveframe)
    ids, ptypes, seqs = [], [], []
    for sf in e.get_saveframes_by_category("entity"):
        ids.append(_first(sf, "ID"))
        ptypes.append(_first(sf, "Polymer_type"))
        s = _first(sf, "Polymer_seq_one_letter_code")
        seqs.append(None if s is None else s.replace("\r", "").replace("\n", ""))
    rec["n_entity_frames"] = len(ids)
    rec["n_entity_ids"] = len(set(ids))
    rec["entity_polymer_types"] = ";".join(str(p) for p in ptypes)
    seqs_nn = [s for s in seqs if s is not None]
    rec["max_seq_len"] = max((len(s) for s in seqs_nn), default=0)
    rec["seq_has_space"] = any((" " in s or "\t" in s) for s in seqs_nn)

    f = {}
    f["multi_entity"] = len(set(ids)) > 1
    f["no_polypeptide"] = not any(
        p is not None and "polypeptide" in str(p) for p in ptypes
    )

    # shifts: makeshift ChemicalShifts.from_entry over all lists with a loop
    acs = e.get_saveframes_by_category("assigned_chemical_shifts")
    comps, atoms = set(), set()
    cs_fail, any_loop = False, False
    for k, sf in enumerate(acs, start=1):
        lp = _loop(sf, "_Atom_chem_shift")
        n_rows = len(lp.data) if lp is not None else 0
        lrec = {
            "entry_id": entry_id,
            "k": k,
            "st_id": _first(sf, "ID"),
            "framecode": _first(sf, "Sf_framecode") or sf.name,
            "cond_label": _first(sf, "Sample_condition_list_label"),
            "n_rows": n_rows,
            "n_bb5": 0,
        }
        if lp is not None and n_rows:
            any_loop = True
            have = {t.lower() for t in lp.tags}
            if not all(c.lower() in have for c in KEEP_COLS):
                cs_fail = True
            rows = _rows(lp, ["Seq_ID", "Comp_ID", "Atom_ID"])
            nb = 0
            for sid, comp, atom in rows:
                try:
                    int(float(sid))
                except (TypeError, ValueError):
                    cs_fail = True
                comps.add(comp)
                atoms.add(atom)
                if atom in ("H", "N", "CA", "CB", "C"):
                    nb += 1
            lrec["n_bb5"] = nb
        lists.append(lrec)
    f["cs_read_fail"] = (not any_loop) or cs_fail
    f["modified_residue"] = bool(comps - STD3)
    rec["nonstd_comp_ids"] = ";".join(sorted(str(c) for c in comps - STD3))[:200]
    f["nonstd_sequence"] = any(not set(s) <= STD1 for s in seqs_nn)
    bad = sorted({ch for s in seqs_nn for ch in set(s) - STD1})
    rec["nonstd_seq_chars"] = "".join(bad)[:50]
    rec["seq_is_dot"] = any(s.strip() in (".", "?") for s in seqs_nn)
    f["no_backbone"] = not any(
        a in ("H", "HA", "N", "CA", "CB", "C")
        or (a is not None and str(a).startswith("HA"))
        for a in atoms
    )

    # solid state
    is_solid = False
    for sf in ei:
        lp = _loop(sf, "_Entry_experimental_methods")
        if lp is not None and lp.data:
            txt = " ".join(
                " ".join("" if v is None else str(v) for v in r)
                for r in _rows(lp, ["Method", "Subtype"])
            )
            is_solid = is_solid or ("solid" in txt.lower())
    if not is_solid and ei:
        is_solid = (
            "solid" in str(_first(ei[0], "Experimental_method_subtype") or ".").lower()
        )
    f["solid_state"] = is_solid

    # denatured: sample keyword (samples holding a real entity) or Physical_state
    per_sample, ent_samples = {}, set()
    for sf in e.get_saveframes_by_category("sample"):
        lp = _loop(sf, "_Sample_component")
        if lp is None:
            continue
        for sid, name, ent in _rows(lp, ["Sample_ID", "Mol_common_name", "Entity_ID"]):
            hit = (not _isnull(name)) and any(
                kw in str(name).strip().lower() for kw in DENAT_KW
            )
            per_sample[sid] = per_sample.get(sid, False) or hit
            if not _isnull(ent):
                ent_samples.add(sid)
    kw_den = any(per_sample.get(s, False) for s in ent_samples)
    phys = []
    for sf in e.get_saveframes_by_category("assembly"):
        lp = _loop(sf, "_Entity_assembly")
        if lp is not None:
            phys += [r[0] for r in _rows(lp, ["Physical_state"])]
    phys_den = any(p is not None and "denatur" in str(p).lower() for p in phys)
    f["denatured"] = kw_den or phys_den
    rec["denatured_keyword"] = kw_den
    rec["denatured_physical_state"] = phys_den
    f["too_long"] = any(len(s) > 500 for s in seqs_nn)
    rec.update(f)

    # sample conditions -> per list pH / temperature
    conds = {}
    for sf in e.get_saveframes_by_category("sample_conditions"):
        fc = _first(sf, "Sf_framecode") or sf.name
        row = {}
        lp = _loop(sf, "_Sample_condition_variable")
        if lp is not None:
            for typ, val in _rows(lp, ["Type", "Val"]):
                if typ is None:
                    continue
                t = typ.strip("*")
                if not t or t in (".", "?"):
                    continue
                row[t] = _num(val)
        conds[fc] = row
    for lrec in lists:
        lab = lrec["cond_label"] or "."
        if lab == ".":
            cands = list(conds) if len(conds) == 1 else None
        else:
            cands = [lab.split("$")[-1]]
        ph_raw = t_raw = None
        if cands:
            c = [conds[x] for x in cands if x in conds]
            if c:
                ph_raw = c[0].get("pH")
                t_raw = c[0].get("temperature")
        ph = _parse_ph(
            ph_raw if not (isinstance(ph_raw, float) and np.isnan(ph_raw)) else None
        )
        tt = _parse_temp(
            t_raw if not (isinstance(t_raw, float) and np.isnan(t_raw)) else None
        )
        lrec["rb_ph"] = ph
        lrec["rb_temp"] = tt
    return rec, lists


def build_features(refresh: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    """entry_features of every snapshot entry as two tables (entries, lists), cached in
    OUT and re-parsed when the snapshot or the parsing code changed, or on ``refresh``."""
    ef, lf = (
        OUT / "snapshot_entry_features.parquet",
        OUT / "snapshot_list_features.parquet",
    )
    key = cache_key(
        snapshot=str(SNAP),
        snapshot_digest=snapshot_digest(SNAP),
        code=code_digest(
            entry_features, _first, _isnull, _num, _parse_ph, _parse_temp, _loop, _rows
        ),
    )
    if not refresh and cached(ef, key) and cached(lf, key):
        log(f"reading cached {ef.name}, {lf.name}")
        return pd.read_parquet(ef), pd.read_parquet(lf)
    ids = sorted(
        (p.name[3:] for p in SNAP.iterdir() if p.is_dir() and p.name.startswith("bmr")),
        key=int,
    )
    log(f"parsing {len(ids)} snapshot entries (serial)")
    erecs, lrecs, t0 = [], [], time.time()
    for i, eid in enumerate(ids, 1):
        r, ls = entry_features(eid)
        erecs.append(r)
        lrecs += ls
        if i % 2000 == 0:
            log(f"  {i}/{len(ids)}  {time.time() - t0:.0f} s")
    E = pd.DataFrame(erecs)
    L = pd.DataFrame(lrecs)
    E.to_parquet(ef, index=False)
    L.to_parquet(lf, index=False)
    stamp(ef, key)
    stamp(lf, key)
    return E, L


# --------------------------------------------------------------------------------------
# 2. reproduction of the rBMRB pipeline on the snapshot
# --------------------------------------------------------------------------------------
def list_flags(E: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    """Every snapshot list with its entry's filter flags and the list-level ones, the
    predicted outcome of each stage and ``first_fail`` (the first filter in ALL_FILTERS
    order that drops it, else ``pass``)."""
    X = L.merge(
        E[["entry_id", "parse_error", "first_release_date", *ENTRY_FILTERS]],
        on="entry_id",
        how="left",
    )
    X["key"] = X.entry_id + "_" + X.k.astype(str)
    X["ph_missing"] = X.rb_ph.isna()
    X["ph_out"] = X.rb_ph.notna() & ((X.rb_ph < PH_MIN) | (X.rb_ph > PH_MAX))
    X["temp_missing"] = X.rb_temp.isna()
    X["temp_out"] = X.rb_temp.notna() & (
        (X.rb_temp < TEMP_MIN_K) | (X.rb_temp > TEMP_MAX_K)
    )
    X["noref_empty"] = X.n_bb5 == 0
    X["noref_mismatch"] = X.key.isin(NOREF_MISMATCH)
    for c in ENTRY_FILTERS:
        X[c] = X[c].fillna(False).astype(bool)
    X["pred_entry_pass"] = ~X[ENTRY_FILTERS].any(axis=1)
    X["pred_stage2"] = X.pred_entry_pass & ~X[
        ["ph_missing", "ph_out", "temp_missing", "temp_out"]
    ].any(axis=1)
    X["pred_noref"] = X.pred_stage2 & ~X.noref_empty & ~X.noref_mismatch
    X["first_fail"] = "pass"
    for c in ALL_FILTERS[::-1]:
        X.loc[X[c], "first_fail"] = c
    return X


def waterfall_entries(E: pd.DataFrame) -> dict:
    """Entries dropped by each entry-level filter in turn, and those left."""
    left = E[E.parse_error.isna()].copy()
    out = {"start": int(len(left))}
    for c in ENTRY_FILTERS:
        n = int(left[c].sum())
        out[c] = n
        left = left[~left[c]]
    out["entries_left"] = int(len(left))
    return out


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def vc(s: pd.Series) -> dict:
    """value_counts (nulls included) as ``{str: int}``."""
    return {str(k): int(v) for k, v in s.value_counts(dropna=False).items()}


def disorder_stats(
    df: pd.DataFrame, rng: np.random.Generator, n_boot: int = 1000
) -> dict:
    """Residue-level shares over scored residues, with a 95 % CI from a bootstrap over
    sequence groups (chains of one sequence are not independent)."""
    if len(df) == 0:
        return {"n_chains": 0}
    nd = df.n_dis.to_numpy(float)
    nsc = df.n_sc.to_numpy(float)
    no = df.n_ord.to_numpy(float)
    nc = df.n_conf.to_numpy(float)
    tot = nsc.sum()
    res = {
        "n_chains": int(len(df)),
        "n_chains_scored": int((nsc > 0).sum()),
        "n_scored_residues": int(tot),
        "frac_dis_ge035": float(nd.sum() / tot) if tot else None,
        "frac_ord_lt015": float(no.sum() / tot) if tot else None,
        "frac_conf_ge070": float(nc.sum() / tot) if tot else None,
    }
    m = nsc > 0
    fr = nd[m] / nsc[m]
    res["chain_median_frac_dis"] = float(np.median(fr)) if m.any() else None
    res["chains_frac_ge50pct_dis"] = float((fr >= 0.5).mean()) if m.any() else None
    grp = df.groupby("sequence_group")[["n_dis", "n_sc"]].sum()
    if tot and len(grp) > 1:
        gd, gs = grp.n_dis.to_numpy(float), grp.n_sc.to_numpy(float)
        idx = rng.integers(0, len(grp), size=(n_boot, len(grp)))
        b = gd[idx].sum(1) / np.maximum(gs[idx].sum(1), 1)
        res["n_sequence_groups"] = int(len(grp))
        res["frac_dis_ge035_ci95"] = [
            float(np.quantile(b, 0.025)),
            float(np.quantile(b, 0.975)),
        ]
    return res


def tier_rank(t) -> int:
    """Index of tier ``t`` in TIERS (stricter is higher), -1 for no tier."""
    return TIERS.index(t) if isinstance(t, str) and t in TIERS else -1


def _head(d: dict, n: int) -> dict:
    """The first ``n`` items of ``d``."""
    return dict(list(d.items())[:n])


# --------------------------------------------------------------------------------------
# 2. dump date and the validation of the reproduction
# --------------------------------------------------------------------------------------
def dump_date(
    E: pd.DataFrame, X: pd.DataFrame, rb_entries: set, R: dict
) -> pd.DataFrame:
    """R["dump_date"]: the dump's lower bound (latest first release of an rBMRB entry).
    Adds ``in_rbmrb_entry``, ``release`` and ``after_dump`` to ``E`` and returns ``X``
    with ``after_dump``."""
    E["in_rbmrb_entry"] = E.entry_id.isin(rb_entries)
    rd = pd.to_datetime(E.first_release_date, errors="coerce")
    E["release"] = rd
    d_low = rd[E.in_rbmrb_entry].max()
    q = rd[E.in_rbmrb_entry].quantile([0.5, 0.99, 0.999])
    after = E[rd > d_low]
    before = E[rd <= d_low]
    R["dump_date"] = {
        "lower_bound_max_release_of_rbmrb_entries": str(d_low.date()),
        "rbmrb_entry_release_quantiles": {str(k): str(v.date()) for k, v in q.items()},
        "snapshot_entries_released_le_bound": int(len(before)),
        "snapshot_entries_released_after_bound": int(len(after)),
        "snapshot_entries_no_release_date": int(rd.isna().sum()),
        "readme_dump_entries": README_COUNTS["dump_entries"],
        "rbmrb_entries_missing_from_snapshot": RBMRB_ENTRIES_WITHDRAWN,
        "note": "snapshot entries released <= bound + 5 withdrawn rBMRB entries ~ dump size",
    }
    # entries after the bound by month
    R["dump_date"]["after_bound_by_month"] = vc(after.release.dt.strftime("%Y-%m"))
    # rBMRB entries by release month in the last months
    R["dump_date"]["rbmrb_entries_last_months"] = vc(
        E.release[
            E.in_rbmrb_entry & (E.release > d_low - pd.Timedelta(days=150))
        ].dt.strftime("%Y-%m")
    )
    log(json.dumps(R["dump_date"], indent=1)[:1500])
    E["after_dump"] = rd > d_low
    X = X.merge(E[["entry_id", "after_dump"]], on="entry_id", how="left")
    X["after_dump"] = X.after_dump.fillna(False).astype(bool)
    return X


def reproduction(E: pd.DataFrame, X: pd.DataFrame, rb_keys: set, R: dict) -> None:
    """R["reproduction"]: the reproduced filters on the pre-dump snapshot against the
    README counts (entry and list waterfalls) and against the real noref_v1 key set
    (confusion matrix, examples)."""
    Xb = X[~X.after_dump & X.parse_error.isna()]
    Eb = E[~E.after_dump & E.parse_error.isna()]
    R["reproduction"] = {
        "entry_waterfall_pre_dump_snapshot": waterfall_entries(Eb),
        "entry_waterfall_full_snapshot": waterfall_entries(E[E.parse_error.isna()]),
        "readme_counts": README_COUNTS,
    }
    pe = Xb[Xb.pred_entry_pass]
    R["reproduction"]["lists_of_passing_entries_pre_dump"] = int(len(pe))
    s = pe.copy()
    ph_drop = int((s.ph_missing | s.ph_out).sum())
    s = s[~(s.ph_missing | s.ph_out)]
    t_drop = int((s.temp_missing | s.temp_out).sum())
    s = s[~(s.temp_missing | s.temp_out)]
    R["reproduction"]["list_waterfall_pre_dump"] = {
        "lists": int(len(pe)),
        "ph": ph_drop,
        "ph_missing": int(pe.ph_missing.sum()),
        "ph_out": int(pe.ph_out.sum()),
        "temp": t_drop,
        "stage2": int(len(s)),
        "noref_empty": int(s.noref_empty.sum()),
        "noref_mismatch": int(s.noref_mismatch.sum()),
        "noref": int((~s.noref_empty & ~s.noref_mismatch).sum()),
    }
    tp = int(((Xb.pred_noref) & (Xb.in_noref)).sum())
    fp = int(((Xb.pred_noref) & (~Xb.in_noref)).sum())
    fn_all = X[(~X.pred_noref) & (X.in_noref)]
    fn = int(len(fn_all))
    R["reproduction"]["confusion_pre_dump_lists"] = {
        "pred_pass_and_in_rbmrb": tp,
        "pred_pass_not_in_rbmrb": fp,
        "pred_fail_but_in_rbmrb": fn,
        "pred_fail_not_in_rbmrb": int(((~Xb.pred_noref) & (~Xb.in_noref)).sum()),
        "rbmrb_noref_keys_total": len(rb_keys),
        "rbmrb_keys_in_snapshot_lists": int(X.in_noref.sum()),
        "recall": tp / max(1, int(Xb.in_noref.sum())),
        "precision": tp / max(1, tp + fp),
    }
    R["reproduction"]["fn_first_fail"] = vc(fn_all.first_fail)
    R["reproduction"]["fn_after_dump"] = int(fn_all.after_dump.sum())
    fp_df = Xb[(Xb.pred_noref) & (~Xb.in_noref)]
    R["reproduction"]["fp_examples"] = fp_df.key.head(30).tolist()
    R["reproduction"]["fp_by_release_year"] = vc(
        pd.to_datetime(fp_df.first_release_date, errors="coerce").dt.year
    )
    R["reproduction"]["fn_examples"] = (
        fn_all[["key", "first_fail"]].head(30).values.tolist()
    )
    # rbmrb keys whose snapshot list is after the bound (should be 0 by construction)
    R["reproduction"]["rbmrb_keys_after_bound"] = int((X.in_noref & X.after_dump).sum())
    log(json.dumps(R["reproduction"], indent=1, default=str)[:4000])


# --------------------------------------------------------------------------------------
# 3. TriZOD chains
# --------------------------------------------------------------------------------------
def coverage_reason(r) -> str:
    """A chain's coverage category: where it sits in rBMRB, else ``after_dump``, else
    the first rBMRB filter that drops its list."""
    if r.in_rbmrb:
        if r.in_lacs_v2:
            return "in_rbmrb_v2"
        if r.in_panav_v1 and not r.in_lacs_v1:
            return "in_rbmrb_noref_lacs_dropped"
        if r.in_lacs_v1 and not r.in_panav_v1:
            return "in_rbmrb_noref_panav_dropped"
        if not r.in_lacs_v1 and not r.in_panav_v1:
            return "in_rbmrb_noref_both_dropped"
        return "in_rbmrb_noref_other"
    if r.after_dump:
        return "after_dump"
    if r.first_fail != "pass":
        return r.first_fail
    return "unexplained_pred_pass"


def trizod_chains(lists: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    """The release's chains with their G counts (``n_sc``, ``n_dis``, ``n_ord``,
    ``n_conf``), the matched rBMRB key of their list (``rep_id`` = the representative
    chain), the snapshot list's filter flags and ``coverage`` (coverage_reason)."""
    cols = [
        "id",
        "entry_id",
        "st_id",
        "entity_id",
        "entity_assem_id",
        "sequence",
        "sequence_group",
        "length",
        "split",
        "train_tier",
        "pool_tier",
        "n_entities",
        "physical_state",
        "ph",
        "temperature",
        "is_bound",
        "has_non_polymer",
        "multi_protein_assembly",
        "sample_state_evidence",
        "cosolvent_evidence",
        "n_scored",
        "gscores",
        "mask",
        "temperature_placeholder",
    ]
    T = pq.read_table(REL / "trizod_dataset.parquet", columns=cols).to_pandas()
    log(f"TriZOD chains {len(T)}")
    g = T.gscores.map(lambda a: np.asarray(a, float))
    T["n_sc"] = g.map(lambda a: int(np.isfinite(a).sum()))
    T["n_dis"] = g.map(lambda a: int((a >= G_DIS).sum()))
    T["n_ord"] = g.map(lambda a: int((a < G_ORD).sum()))
    T["n_conf"] = g.map(lambda a: int((a >= G_CONF).sum()))
    assert (T.n_sc == T.n_scored).all()
    T = T.drop(columns=["gscores", "mask"])

    matched = lists[lists.match_status == "matched"]
    m_lists = matched[
        [
            "entry_id",
            "st_id",
            "key",
            "in_lacs_v2",
            "in_panav_v1",
            "in_lacs_v1",
            "trizod_id",
        ]
    ].drop_duplicates(["entry_id", "st_id"])
    assert len(m_lists) == len(matched)
    T = T.merge(
        m_lists.rename(columns={"trizod_id": "rep_id"}),
        on=["entry_id", "st_id"],
        how="left",
    )
    T["in_rbmrb"] = T.key.notna()
    T["is_rep"] = T.id == T.rep_id
    for c in ["in_lacs_v2", "in_panav_v1", "in_lacs_v1"]:
        T[c] = T[c].fillna(False).astype(bool)
    # list flags for every chain: (entry_id, st_id) -> snapshot list (first k with that ID)
    XL = X.drop_duplicates(["entry_id", "st_id"])
    T = T.merge(
        XL[
            [
                "entry_id",
                "st_id",
                "k",
                "after_dump",
                "pred_noref",
                "first_fail",
                "rb_ph",
                "rb_temp",
                "first_release_date",
                *ALL_FILTERS,
            ]
        ],
        on=["entry_id", "st_id"],
        how="left",
        suffixes=("", "_snap"),
    )
    assert T.first_fail.notna().all(), "every TriZOD list must be in the snapshot"
    T["coverage"] = T.apply(coverage_reason, axis=1)
    return T


def chain_waterfall(T: pd.DataFrame, R: dict) -> None:
    """R["trizod_chains"] counts and the first-reason waterfalls (chains, filters before
    the dump date) and R["trizod_lists_waterfall_first_reason"] (lists)."""
    cov = T.coverage.value_counts()
    R["trizod_chains"] = {
        "n_chains": int(len(T)),
        "n_entries": int(T.entry_id.nunique()),
        "n_lists": int(T[["entry_id", "st_id"]].drop_duplicates().shape[0]),
        "chains_in_rbmrb_noref": int(T.in_rbmrb.sum()),
        "chains_in_rbmrb_v2": int(T.in_lacs_v2.sum()),
        "lists_in_rbmrb_noref": int(
            T[T.in_rbmrb][["entry_id", "st_id"]].drop_duplicates().shape[0]
        ),
        "chains_in_rbmrb_non_representative": int((T.in_rbmrb & ~T.is_rep).sum()),
        "waterfall_first_reason": {k: int(cov.get(k, 0)) for k in COVERAGE_ORDER},
    }
    wf = R["trizod_chains"]["waterfall_first_reason"]
    assert sum(wf.values()) == len(T)
    # the same with the filters before the dump date: of the chains outside rBMRB, which
    # would a filter exclude anyway, and which only the dump date
    ff = T.coverage.where(
        T.in_rbmrb | ~T.after_dump,
        T.first_fail.where(T.first_fail != "pass", "after_dump"),
    )
    cff = ff.value_counts()
    R["trizod_chains"]["waterfall_first_reason_filters_first"] = {
        k: int(cff.get(k, 0)) for k in COVERAGE_ORDER
    }
    R["trizod_chains"]["after_dump_chains_pass_all_filters"] = int(
        (T.after_dump & ~T.in_rbmrb & (T.first_fail == "pass")).sum()
    )
    # the same at list level
    TL = T.drop_duplicates(["entry_id", "st_id"])
    cl = TL.coverage.value_counts()
    R["trizod_lists_waterfall_first_reason"] = {
        k: int(cl.get(k, 0)) for k in COVERAGE_ORDER
    }


def chain_filter_details(T: pd.DataFrame, E: pd.DataFrame, R: dict) -> None:
    """More of R["trizod_chains"]: non-exclusive filter flags and their combinations,
    condition values and agreement, and a breakdown of each main filter reason."""
    # non-exclusive filter flags among chains not in rBMRB and released before the bound
    out_pre = T[~T.in_rbmrb & ~T.after_dump]
    R["trizod_chains"]["not_in_rbmrb_pre_dump"] = int(len(out_pre))
    R["trizod_chains"]["not_in_rbmrb_after_dump"] = int(
        (~T.in_rbmrb & T.after_dump).sum()
    )
    R["trizod_chains"]["marginal_flag_counts_not_in_rbmrb_pre_dump"] = {
        c: int(out_pre[c].sum()) for c in ALL_FILTERS
    }
    R["trizod_chains"]["marginal_flag_counts_all_chains"] = {
        c: int(T[c].sum()) for c in ALL_FILTERS
    }
    R["trizod_chains"]["sole_reason_counts_not_in_rbmrb_pre_dump"] = {
        c: int((out_pre[c] & (out_pre[ALL_FILTERS].sum(axis=1) == 1)).sum())
        for c in ALL_FILTERS
    }
    combo = out_pre[ALL_FILTERS].apply(
        lambda r: "+".join(c for c in ALL_FILTERS if r[c]) or "none", axis=1
    )
    R["trizod_chains"]["upset_top_combinations_not_in_rbmrb_pre_dump"] = {
        k: int(v) for k, v in combo.value_counts().head(20).items()
    }
    # condition-imputation effect: TriZOD chains whose list lacks a deposited pH / temperature
    R["trizod_chains"]["ph_missing_rbmrb_style"] = {
        "chains": int(T.ph_missing.sum()),
        "trizod_ph_value_counts_top": _head(vc(T.ph[T.ph_missing].round(2)), 5),
    }
    R["trizod_chains"]["temp_missing_rbmrb_style"] = {
        "chains": int(T.temp_missing.sum()),
        "trizod_temperature_value_counts_top": _head(
            vc(T.temperature[T.temp_missing].round(1)), 5
        ),
    }
    both = T.rb_ph.notna() & T.ph.notna()
    R["trizod_chains"]["ph_agreement_where_both"] = {
        "n": int(both.sum()),
        "abs_diff_le_0.01": int(((T.rb_ph - T.ph).abs()[both] <= 0.01).sum()),
    }
    bt = T.rb_temp.notna() & T.temperature.notna()
    R["trizod_chains"]["temp_agreement_where_both"] = {
        "n": int(bt.sum()),
        "abs_diff_le_0.5": int(((T.rb_temp - T.temperature).abs()[bt] <= 0.5).sum()),
    }
    # multi-entity breakdown: what is the second entity?
    me = out_pre[out_pre.multi_entity]
    R["trizod_chains"]["multi_entity_not_in_rbmrb_pre_dump"] = {
        "chains": int(len(me)),
        "is_bound": vc(me.is_bound),
        "has_non_polymer": vc(me.has_non_polymer),
        "multi_protein_assembly": vc(me.multi_protein_assembly),
        "n_entities": vc(me.n_entities),
    }
    # TriZOD physical state of rBMRB 'denatured' chains and vice versa
    R["trizod_chains"]["physical_state_of_rbmrb_denatured"] = vc(
        T.physical_state[T.denatured]
    )
    R["trizod_chains"]["physical_state_in_rbmrb"] = vc(T.physical_state[T.in_rbmrb])
    R["trizod_chains"]["length_gt500_chains"] = int((T.length > 500).sum())
    # temperature / pH: how far outside, and is it a unit reading (rBMRB ignores units)?
    to = T[T.coverage == "temp_out"]
    win_t = to.temperature.between(TEMP_MIN_K, TEMP_MAX_K)
    R["trizod_chains"]["temp_out_first_reason"] = {
        "chains": int(len(to)),
        "rb_temp_lt293": int((to.rb_temp < TEMP_MIN_K).sum()),
        "rb_temp_gt313": int((to.rb_temp > TEMP_MAX_K).sum()),
        "rb_temp_le_100_probably_celsius": int((to.rb_temp <= 100).sum()),
        "trizod_temperature_in_293_313": int(win_t.sum()),
        "rb_temp_of_those_top": _head(vc(to.rb_temp[win_t]), 8),
        "trizod_temperature_bins": vc(
            pd.cut(to.temperature, [0, 273, 283, 293, 313, 323, 400]).astype(str)
        ),
    }
    po = T[T.coverage == "ph_out"]
    R["trizod_chains"]["ph_out_first_reason"] = {
        "chains": int(len(po)),
        "rb_ph_lt4.5": int((po.rb_ph < PH_MIN).sum()),
        "rb_ph_gt8.5": int((po.rb_ph > PH_MAX).sum()),
        "trizod_ph_in_4.5_8.5": int(po.ph.between(PH_MIN, PH_MAX).sum()),
        "rb_ph_bins": vc(pd.cut(po.rb_ph, [-1, 3, 4, 4.5, 8.5, 9, 10, 15]).astype(str)),
    }
    tm = T[T.coverage.isin(["ph_missing", "temp_missing"])]
    R["trizod_chains"]["cond_missing_first_reason_trizod_values"] = {
        "ph_missing_trizod_ph": _head(vc(T.ph[T.coverage == "ph_missing"].round(2)), 5),
        "temp_missing_trizod_temperature": _head(
            vc(T.temperature[T.coverage == "temp_missing"].round(1)), 5
        ),
        "n": int(len(tm)),
    }
    # non-standard sequence characters of the chains whose first reason is nonstd_sequence
    ns = T[T.coverage == "nonstd_sequence"].merge(
        E[["entry_id", "nonstd_seq_chars", "seq_is_dot"]], on="entry_id", how="left"
    )
    R["trizod_chains"]["nonstd_sequence_first_reason_chars"] = vc(ns.nonstd_seq_chars)
    R["trizod_chains"]["nonstd_sequence_first_reason_trizod_seq_has_X"] = (
        int(ns.sequence.str.contains("[XUZ]").sum()) if "sequence" in ns else None
    )
    allns = T[T.nonstd_sequence].merge(
        E[["entry_id", "nonstd_seq_chars", "seq_is_dot"]], on="entry_id", how="left"
    )
    R["trizod_chains"]["nonstd_sequence_any_seq_is_dot"] = int(allns.seq_is_dot.sum())
    # modified residues: comp ids
    mr = T[T.coverage == "modified_residue"].merge(
        E[["entry_id", "nonstd_comp_ids"]], on="entry_id"
    )
    R["trizod_chains"]["modified_residue_first_reason_top_comp_ids"] = dict(
        Counter(c for v in mr.nonstd_comp_ids for c in v.split(";") if c).most_common(
            15
        )
    )
    # after-dump chains that would pass rBMRB's filters today
    ad = T[T.coverage == "after_dump"]
    R["trizod_chains"]["after_dump_chains_pred_pass"] = int(ad.pred_noref.sum())
    R["trizod_chains"]["after_dump_chains_first_fail"] = vc(ad.first_fail)
    # rBMRB's filters applied to every TriZOD chain, regardless of release date
    R["trizod_chains"]["chains_passing_rbmrb_filters_any_date"] = int(
        T.pred_noref.sum()
    )
    R["trizod_chains"]["chains_passing_rbmrb_filters_pre_dump"] = int(
        (T.pred_noref & ~T.after_dump).sum()
    )
    R["trizod_chains"]["chains_passing_and_in_rbmrb"] = int(
        (T.pred_noref & T.in_rbmrb).sum()
    )


def by_group(T: pd.DataFrame, R: dict) -> None:
    """R["by_group"]: coverage of every split, of the train representatives and of the
    pool per tier."""
    groups = {"all": T}
    for s_ in ["train", "redundant", "test_trizod", "test_chezod117", "excluded"]:
        groups[f"split={s_}"] = T[T.split == s_]
    for t in TIERS:
        r = TIERS.index(t)
        groups[f"train_reps_{t}"] = T[
            (T.split == "train") & (T.train_tier.map(tier_rank) >= r)
        ]
        groups[f"pool_{t}"] = T[T.pool_tier.map(tier_rank) >= r]
    bys = {}
    for name, df in groups.items():
        cc = df.coverage.value_counts()
        bys[name] = {
            "n": int(len(df)),
            "in_rbmrb_noref": int(df.in_rbmrb.sum()),
            "in_rbmrb_v2": int(df.in_lacs_v2.sum()),
            "frac_in_noref": float(df.in_rbmrb.mean()) if len(df) else None,
            "frac_in_v2": float(df.in_lacs_v2.mean()) if len(df) else None,
            "reasons": {k: int(cc.get(k, 0)) for k in COVERAGE_ORDER if cc.get(k, 0)},
        }
    R["by_group"] = bys


def rbmrb_side(
    lists: pd.DataFrame, T: pd.DataFrame, X: pd.DataFrame, E: pd.DataFrame, R: dict
) -> None:
    """R["rbmrb_side"]: each rBMRB variant's lists by match status and TriZOD split and
    tier; writes rbmrb_unmatched_lists.tsv (the unmatched lists' snapshot features)."""
    rbm = lists.copy()
    tzs = T[["id", "split", "train_tier", "pool_tier"]].rename(
        columns={"id": "trizod_id"}
    )
    rbm = rbm.merge(tzs, on="trizod_id", how="left")
    R["rbmrb_side"] = {}
    for var, mask in [
        ("noref_v1", rbm.in_noref_v1),
        ("lacs_v2", rbm.in_lacs_v2),
        ("panav_v1", rbm.in_panav_v1),
        ("lacs_v1", rbm.in_lacs_v1),
    ]:
        d = rbm[mask]
        R["rbmrb_side"][var] = {
            "keys": int(len(d)),
            "match_status": vc(d.match_status),
            "frac_matched": float((d.match_status == "matched").mean()),
            "split": vc(d.split),
            "train_tier": vc(d.train_tier),
            "pool_tier": vc(d.pool_tier),
            "in_trizod_train_reps_unfiltered": int((d.split == "train").sum()),
            "in_trizod_train_reps_moderate_or_stricter": int(
                ((d.split == "train") & d.train_tier.map(tier_rank).ge(2)).sum()
            ),
            "in_trizod_any_tier_pool": int(d.pool_tier.notna().sum()),
        }
    # unmatched rBMRB lists: snapshot features
    um = lists[lists.match_status != "matched"][
        [
            "key",
            "entry_id",
            "k",
            "st_id",
            "match_status",
            "in_lacs_v2",
            "rbmrb_length",
            "n_rb_noref_H",
            "n_rb_noref_N",
            "n_rb_noref_CA",
            "n_rb_noref_CB",
            "n_rb_noref_C",
        ]
    ]
    um = um.merge(
        X[["key", "first_fail", "n_rows", "n_bb5", "rb_ph", "rb_temp"]],
        on="key",
        how="left",
    )
    um = um.merge(
        E[
            [
                "entry_id",
                "entity_polymer_types",
                "n_entity_frames",
                "max_seq_len",
                "first_release_date",
            ]
        ],
        on="entry_id",
        how="left",
    )
    um["n_rb_bb"] = um[
        [
            "n_rb_noref_H",
            "n_rb_noref_N",
            "n_rb_noref_CA",
            "n_rb_noref_CB",
            "n_rb_noref_C",
        ]
    ].sum(axis=1)
    um.to_csv(OUT / "rbmrb_unmatched_lists.tsv", sep="\t", index=False)
    u = um[um.match_status.isin(["entry_not_in_trizod", "list_not_in_trizod"])]
    R["rbmrb_side"]["unmatched"] = {
        "n": int(len(um)),
        "match_status": vc(um.match_status),
        "in_v2": int(um.in_lacs_v2.sum()),
        "trizod_excluded_lists_rbmrb_len_median": float(u.rbmrb_length.median()),
        "trizod_excluded_lists_rbmrb_len_lt20": int((u.rbmrb_length < 20).sum()),
        "trizod_excluded_lists_n_rb_bb_median": float(u.n_rb_bb.median()),
        "trizod_excluded_lists_n_rb_bb_lt10": int((u.n_rb_bb < 10).sum()),
        "trizod_excluded_lists_reproduced_pass": int((u.first_fail == "pass").sum()),
    }


def disorder(T: pd.DataFrame, rng: np.random.Generator, R: dict) -> None:
    """R["disorder"]: disorder_stats of the chain groups, in a fixed order (the
    bootstrap draws from ``rng`` one group after the other)."""
    dis = {}
    dgroups = {
        "trizod_all": T,
        "in_rbmrb_noref": T[T.in_rbmrb],
        "in_rbmrb_noref_representatives": T[T.is_rep],
        "in_rbmrb_v2": T[T.in_lacs_v2],
        "not_in_rbmrb": T[~T.in_rbmrb],
        "not_in_rbmrb_pre_dump": T[~T.in_rbmrb & ~T.after_dump],
    }
    for k in [
        "after_dump",
        "multi_entity",
        "denatured",
        "ph_missing",
        "ph_out",
        "temp_missing",
        "temp_out",
        "modified_residue",
        "nonstd_sequence",
        "solid_state",
        "too_long",
        "noref_empty",
        "unexplained_pred_pass",
    ]:
        dgroups[f"first_reason={k}"] = T[T.coverage == k]
    for t in ["unfiltered", "moderate", "strict"]:
        r = TIERS.index(t)
        tr = T[(T.split == "train") & (T.train_tier.map(tier_rank) >= r)]
        dgroups[f"train_reps_{t}"] = tr
        dgroups[f"train_reps_{t}_in_rbmrb"] = tr[tr.in_rbmrb]
        dgroups[f"train_reps_{t}_not_in_rbmrb"] = tr[~tr.in_rbmrb]
    dgroups["test_trizod"] = T[T.split == "test_trizod"]
    dgroups["test_trizod_in_rbmrb"] = T[(T.split == "test_trizod") & T.in_rbmrb]
    # physical state view
    dgroups["trizod_native_only"] = T[T.physical_state == "native"]
    dgroups["in_rbmrb_noref_native_only"] = T[
        T.in_rbmrb & (T.physical_state == "native")
    ]
    # like-for-like on filters: chains that would pass rBMRB's filters (pre-dump), in vs not
    dgroups["pred_pass_pre_dump"] = T[T.pred_noref & ~T.after_dump]
    for k_, df in dgroups.items():
        dis[k_] = disorder_stats(df, rng)
    R["disorder"] = dis
    R["disorder"]["cuts"] = {"disordered": G_DIS, "ordered": G_ORD, "confident": G_CONF}


def overlap(T: pd.DataFrame, matched: pd.DataFrame, v2_keys: set, R: dict) -> None:
    """R["overlap"]: the like-for-like overlap, lists, chains and residues with both an
    rBMRB raw value and a TriZOD G-score."""
    res = pq.read_table(
        MATCH / "residues.parquet",
        columns=[
            "key",
            "rb_idx",
            "atom",
            "rb_noref",
            "rb_lacs",
            "rb_panav",
            "tz_scored",
            "tz_val_ppm",
        ],
    ).to_pandas()
    res = res[res.key.isin(set(matched.key))]
    per_res = res.groupby(["key", "rb_idx"]).agg(
        any_noref=("rb_noref", lambda s: s.notna().any()),
        tz_scored=("tz_scored", lambda s: bool(s.fillna(False).any())),
    )
    per_res = per_res.reset_index()
    per_res["v2"] = per_res.key.isin(v2_keys)
    rep = T[T.is_rep]
    R["overlap"] = {
        "lists_matched_noref": int(len(matched)),
        "lists_matched_v2": int(matched.in_lacs_v2.sum()),
        "trizod_chains_on_matched_lists": int(T.in_rbmrb.sum()),
        "representative_chains_scored_residues": int(rep.n_sc.sum()),
        "representative_chains_scored_residues_v2": int(rep[rep.in_lacs_v2].n_sc.sum()),
        "residues_with_rbmrb_noref_value_and_trizod_gscore": int(
            (per_res.any_noref & per_res.tz_scored).sum()
        ),
        "residues_with_rbmrb_noref_value_and_trizod_gscore_v2": int(
            (per_res.any_noref & per_res.tz_scored & per_res.v2).sum()
        ),
        "residues_with_rbmrb_noref_value": int(per_res.any_noref.sum()),
        "trizod_scored_residues_total": int(T.n_sc.sum()),
        "frac_trizod_scored_residues_on_rbmrb_lists": float(
            T[T.in_rbmrb].n_sc.sum() / T.n_sc.sum()
        ),
        "frac_trizod_scored_residues_on_rbmrb_v2_lists": float(
            T[T.in_lacs_v2].n_sc.sum() / T.n_sc.sum()
        ),
    }
    log(json.dumps(R["overlap"], indent=1))


def write_tables(T: pd.DataFrame, X: pd.DataFrame, R: dict) -> None:
    """chain_coverage.parquet, snapshot_list_flags.parquet and results.json."""
    keep = [
        "id",
        "entry_id",
        "st_id",
        "k",
        "key",
        "rep_id",
        "is_rep",
        "in_rbmrb",
        "in_lacs_v2",
        "in_panav_v1",
        "in_lacs_v1",
        "coverage",
        "after_dump",
        "first_release_date",
        "pred_noref",
        "first_fail",
        *ALL_FILTERS,
        "rb_ph",
        "rb_temp",
        "ph",
        "temperature",
        "split",
        "train_tier",
        "pool_tier",
        "n_entities",
        "physical_state",
        "is_bound",
        "length",
        "n_sc",
        "n_dis",
        "n_ord",
        "n_conf",
    ]
    T[keep].to_parquet(OUT / "chain_coverage.parquet", index=False)
    X.to_parquet(OUT / "snapshot_list_flags.parquet", index=False)

    with open(OUT / "results.json", "w") as fh:
        json.dump(
            R,
            fh,
            indent=1,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        )


# --------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    R: dict = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)

    E, L = build_features(args.refresh)
    R["snapshot"] = {
        "entries": int(len(E)),
        "parse_errors": int(E.parse_error.notna().sum()),
        "lists": int(len(L)),
    }
    log(json.dumps(R["snapshot"]))

    lists = pd.read_parquet(MATCH / "lists.parquet")
    rb_keys = set(lists.key)
    v2_keys = set(lists.key[lists.in_lacs_v2])
    rb_entries = set(lists.entry_id)

    X = list_flags(E, L)
    X["in_noref"] = X.key.isin(rb_keys)
    X["in_v2"] = X.key.isin(v2_keys)
    X["in_panav_v1"] = X.key.isin(set(lists.key[lists.in_panav_v1]))
    X["in_lacs_v1"] = X.key.isin(set(lists.key[lists.in_lacs_v1]))

    X = dump_date(E, X, rb_entries, R)
    reproduction(E, X, rb_keys, R)

    T = trizod_chains(lists, X)
    chain_waterfall(T, R)
    chain_filter_details(T, E, R)
    by_group(T, R)
    rbmrb_side(lists, T, X, E, R)
    disorder(T, rng, R)
    overlap(T, lists[lists.match_status == "matched"], v2_keys, R)

    write_tables(T, X, R)
    plots(T, E, X, R)
    write_md(R)
    log("done")
    return 0


def plots(T, E, X, R):
    """PNG diagnostics: the chain waterfall, release dates and G-score distributions."""
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    # 1 waterfall bar
    wf = R["trizod_chains"]["waterfall_first_reason"]
    ks = [k for k, v in wf.items() if v]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    col = [
        "#2a6f97"
        if k.startswith("in_rbmrb")
        else "#c9a227"
        if k == "after_dump"
        else "#9b2226"
        for k in ks
    ]
    ax.barh(range(len(ks)), [wf[k] for k in ks], color=col)
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels(ks, fontsize=8)
    ax.invert_yaxis()
    for i, k in enumerate(ks):
        ax.text(wf[k], i, f" {wf[k]:,}", va="center", fontsize=7)
    ax.set_xlabel(f"TriZOD chains of {REL.name} (first reason, rBMRB filter order)")
    ax.set_title(f"TriZOD chains vs rBMRB (n = {sum(wf.values()):,})", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "trizod_chain_waterfall.png", dpi=150)
    plt.close(fig)

    # 2 release dates
    fig, ax = plt.subplots(figsize=(8, 3.5))
    d = E[E.release.notna() & (E.release >= "2020-01-01")]
    bins = pd.date_range(
        "2020-01-01", d.release.max() + pd.Timedelta(days=31), freq="MS"
    )
    ax.hist(
        d.release[~d.in_rbmrb_entry], bins=bins, color="#bbbbbb", label="not in rBMRB"
    )
    ax.hist(d.release[d.in_rbmrb_entry], bins=bins, color="#2a6f97", label="in rBMRB")
    ax.axvline(
        pd.Timestamp(R["dump_date"]["lower_bound_max_release_of_rbmrb_entries"]),
        color="k",
        ls="--",
        lw=1,
    )
    ax.set_ylabel("snapshot entries / month")
    ax.legend(fontsize=8)
    ax.set_title(
        "Original release date (2026-11-11 snapshot); dashed = latest rBMRB entry",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(OUT / "release_dates.png", dpi=150)
    plt.close(fig)

    # 3 G-score distribution
    G = pq.read_table(
        REL / "trizod_dataset.parquet", columns=["id", "gscores"]
    ).to_pandas()
    G = G.merge(T[["id", "in_rbmrb", "coverage"]], on="id")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bins = np.linspace(0, 1, 51)
    for lab, m, c in [
        ("in rBMRB (noref)", G.in_rbmrb, "#2a6f97"),
        ("not in rBMRB", ~G.in_rbmrb, "#9b2226"),
        ("first reason = denatured", G.coverage == "denatured", "#e9a03b"),
        ("first reason = multi_entity", G.coverage == "multi_entity", "#6a994e"),
    ]:
        v = np.concatenate([np.asarray(a, float) for a in G.gscores[m]])
        v = v[np.isfinite(v)]
        ax.hist(
            v,
            bins=bins,
            density=True,
            histtype="step",
            lw=1.4,
            color=c,
            label=f"{lab} ({len(v):,} res)",
        )
    for x in (G_ORD, G_DIS, G_CONF):
        ax.axvline(x, color="k", lw=0.6, ls=":")
    ax.set_xlabel("TriZOD G-score (scored residues)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "gscore_distribution.png", dpi=150)
    plt.close(fig)


def _p(x):
    """A share as a percentage with one decimal, ``n/a`` for None."""
    return "n/a" if x is None else f"{100 * x:.1f} %"


def write_md(R):
    """results.md: the main numbers of ``R`` as Markdown tables."""
    tc = R["trizod_chains"]
    rp = R["reproduction"]
    lines = [
        f"# TriZOD ({REL.name}) vs rBMRB: coverage and filters",
        "",
        "Generated by `scripts/rbmrb/analyse_coverage.py`; every number is in `results.json`.",
        "",
    ]
    dd = R["dump_date"]
    lines += [
        "## rBMRB dump date",
        "",
        f"- latest first-release date of any rBMRB entry: **{dd['lower_bound_max_release_of_rbmrb_entries']}**",
        f"- snapshot entries released on or before it: {dd['snapshot_entries_released_le_bound']:,}"
        f" (+{RBMRB_ENTRIES_WITHDRAWN} since withdrawn = {dd['snapshot_entries_released_le_bound'] + RBMRB_ENTRIES_WITHDRAWN:,}; "
        f"README dump: {README_COUNTS['dump_entries']:,}); after it: "
        f"{dd['snapshot_entries_released_after_bound']:,}",
        "",
    ]
    c = rp["confusion_pre_dump_lists"]
    lines += [
        "## Reproduction of the rBMRB filters on the snapshot",
        "",
        f"- pre-dump lists predicted to pass and in rBMRB noref_v1: {c['pred_pass_and_in_rbmrb']:,}; "
        f"predicted pass but absent: {c['pred_pass_not_in_rbmrb']:,}; predicted fail but present: "
        f"{c['pred_fail_but_in_rbmrb']:,} (recall {_p(c['recall'])}, precision {_p(c['precision'])})",
        "",
        "| filter | reproduced (pre-dump snapshot) | README (dump) |",
        "|---|--:|--:|",
    ]
    w = rp["entry_waterfall_pre_dump_snapshot"]
    lines.append(f"| entries | {w['start']:,} | {README_COUNTS['dump_entries']:,} |")
    for k in ENTRY_FILTERS:
        lines.append(f"| {k} | {w[k]:,} | {README_COUNTS[k]:,} |")
    lines.append(
        f"| entries left | {w['entries_left']:,} | {README_COUNTS['entries_left']:,} |"
    )
    lw = rp["list_waterfall_pre_dump"]
    lines += [
        f"| lists | {lw['lists']:,} | {README_COUNTS['lists']:,} |",
        f"| pH | {lw['ph']:,} | {README_COUNTS['ph']:,} |",
        f"| temperature | {lw['temp']:,} | {README_COUNTS['temp']:,} |",
        f"| stage 2 | {lw['stage2']:,} | {README_COUNTS['stage2']:,} |",
        f"| noref | {lw['noref']:,} | {README_COUNTS['noref']:,} |",
        "",
    ]
    lines += [
        "## TriZOD chains: first reason they are not in rBMRB",
        "",
        f"{tc['n_chains']:,} chains, {tc['n_lists']:,} lists, {tc['n_entries']:,} entries. "
        f"In rBMRB (noref_v1 list): {tc['chains_in_rbmrb_noref']:,} chains; in v2: {tc['chains_in_rbmrb_v2']:,}.",
        "",
        "| first reason | chains |",
        "|---|--:|",
    ]
    for k, v in tc["waterfall_first_reason"].items():
        if v:
            lines.append(f"| {k} | {v:,} |")
    lines += [
        "",
        "Non-exclusive flags among the pre-dump chains not in rBMRB "
        f"(n = {tc['not_in_rbmrb_pre_dump']:,}):",
        "",
        "| filter | any | sole reason |",
        "|---|--:|--:|",
    ]
    for k in ALL_FILTERS:
        lines.append(
            f"| {k} | {tc['marginal_flag_counts_not_in_rbmrb_pre_dump'][k]:,} | "
            f"{tc['sole_reason_counts_not_in_rbmrb_pre_dump'][k]:,} |"
        )
    lines += [
        "",
        "## By split and tier",
        "",
        "| group | chains | in rBMRB noref | in v2 |",
        "|---|--:|--:|--:|",
    ]
    for k, v in R["by_group"].items():
        lines.append(
            f"| {k} | {v['n']:,} | {v['in_rbmrb_noref']:,} ({_p(v['frac_in_noref'])}) | "
            f"{v['in_rbmrb_v2']:,} ({_p(v['frac_in_v2'])}) |"
        )
    lines += [
        "",
        "## Disorder content (share of scored residues)",
        "",
        "| group | chains | scored residues | G >= 0.35 [95 % CI, bootstrap of sequence groups] | G < 0.15 | chains >= 50 % disordered |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for k, v in R["disorder"].items():
        if k == "cuts" or not v.get("n_scored_residues"):
            continue
        ci = v.get("frac_dis_ge035_ci95")
        cis = f" [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]" if ci else ""
        lines.append(
            f"| {k} | {v['n_chains']:,} | {v['n_scored_residues']:,} | {_p(v['frac_dis_ge035'])}{cis} | "
            f"{_p(v['frac_ord_lt015'])} | {_p(v['chains_frac_ge50pct_dis'])} |"
        )
    o = R["overlap"]
    lines += [
        "",
        "## Like-for-like overlap",
        "",
        f"- lists: {o['lists_matched_noref']:,} noref_v1, {o['lists_matched_v2']:,} v2 (identical sequences)",
        f"- residues with an rBMRB raw value and a TriZOD G-score: {o['residues_with_rbmrb_noref_value_and_trizod_gscore']:,} "
        f"({o['residues_with_rbmrb_noref_value_and_trizod_gscore_v2']:,} on v2 lists)",
        f"- share of all TriZOD scored residues on rBMRB lists: {_p(o['frac_trizod_scored_residues_on_rbmrb_lists'])} "
        f"(v2: {_p(o['frac_trizod_scored_residues_on_rbmrb_v2_lists'])})",
        "",
    ]
    (OUT / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
