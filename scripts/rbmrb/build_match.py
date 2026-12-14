#!/usr/bin/env python3
"""Match the rBMRB dataset (Zhao et al. 2026) to TriZOD release lists, chains and residues.

Foundation tables for every downstream TriZOD-vs-rBMRB analysis. Read-only on all
inputs; writes only under ``$RBMRB_OUT/match/`` (paths and
release: ``rbmrb_common.py``).

Run (code worktree root)::

    uv run --with pyarrow --with scipy python scripts/rbmrb/build_match.py

Inputs
------
* rBMRB JSON (Zenodo 10.5281/zenodo.24023681 v1.0, CC BY 4.0), pandas
  column-oriented ``{column: {row_index: value}}``:
  ``bmrb_cs_data_withoffset_{noref_v1,lacs_v1,lacs_v2,panav_v1,panav_v2}.json`` and
  ``..._panav_v2_flags_only.json``. The pickle in the same folder is never opened
  (untrusted pickle = code execution).
* The TriZOD release (``rbmrb_common.REL``): ``trizod_dataset.parquet`` (chains) and
  ``trizod_shifts.parquet`` (one row per chain, residue, atom; read with column and
  row-filter pushdown).
* The BMRB snapshot of 2026-11-11 the release was built from
  (``data/raw/bmrb_entries_2026-11-11/bmr<ID>/bmr<ID>_3.str``), parsed with pynmrstar.

Rules
-----
1. **rBMRB keys.** ``entry_ID`` ``bmr<ID>_<k>`` (``<ID>_<k>`` in the flags-only file,
   whose ``bmr`` prefix the curation stripped) -> key ``(entry_id, k)``. The JSON row
   index (``"1"``, ``"2"`` ...) is the position of the record in the curation's stage-2
   pickle; it is identical across variants for the same key (checked) and kept as
   ``rbmrb_row``. The flags-only file named ``v2`` holds the 6,902 PANAV-v1 records
   (Screening_3 cell 5 only strips the prefix of the v1 flag file); its flags are
   checked against ``panav_v1``.

2. **k -> st_id.** Screening_2 builds the keys as ``for assign_name in
   entry.data['assigned_chemical_shifts'].keys(): key = f"{name}_{assign_index}";
   assign_index += 1``, starting at 1. In makeshift 0.2.0 (commit 1bee3eb,
   ``makeshift/entry.py``; not vendored in the rBMRB code, read from GitHub at that
   commit) ``NMRStarEntry._parse`` fills a plain dict saveframe by saveframe in file
   order and ``_restructure`` re-indexes it as ``{Sf_category: {Sf_framecode: sf}}``,
   both by insertion, so ``keys()`` is the assigned_chemical_shifts saveframes **in
   file order**, every one of them, including a frame without an ``_Atom_chem_shift``
   loop (it still advances ``assign_index``; it simply yields no record later). So
   ``k`` = 1-based rank of the saveframe among all saveframes with
   ``Sf_category == assigned_chemical_shifts`` in file order of the snapshot file, and
   ``st_id`` = that saveframe's ``_Assigned_chem_shift_list.ID``. Only caveat: makeshift
   collapses two saveframes sharing an ``Sf_framecode`` (kept at the first's position
   with the second's content); such entries are counted (``dup_framecode``). The
   assumption is checked by shift content (rule 5): the deposited values of the k-th
   list must reproduce the rBMRB ``noref`` values exactly.
   The rBMRB dump (16,991 entries, date not stated in the curation README or
   notebooks) is not the 2026-11-11 snapshot: entries missing from the snapshot or
   re-versioned since are possible and are recorded.

3. **List -> TriZOD chain.** Candidates = rows of ``trizod_dataset.parquet`` with the
   same ``(entry_id, st_id)``. rBMRB keeps single-entity entries only, so candidates
   differ by entity assembly (homo-oligomers, conformers). rBMRB's arrays are built
   from **all** rows of the list: makeshift ignores ``Entity_assembly_ID``, and the
   notebooks average every ``(Seq_ID, Atom_ID)`` duplicate. The representative chain
   is chosen by, in order: (a) entity == the snapshot's first entity (the one whose
   sequence rBMRB used), (b) the most rBMRB-noref shifts reproduced exactly by the
   chain's deposited values, (c) sequence identical to rBMRB's, (d) most
   ``total_bbshifts`` (the fig2b_panav.match_st rule), (e) smallest ``id``. Every
   candidate is listed in ``trizod_candidate_ids``; the residue table also carries
   ``tz_val_ppm_listmean``, the mean deposited value over all candidate chains with
   the representative's sequence, which mirrors rBMRB's cross-assembly averaging.

4. **Residue alignment.** rBMRB arrays are indexed by ``Seq_ID - 1`` into its
   ``sequence`` (the snapshot's first entity ``Polymer_seq_one_letter_code``);
   TriZOD's by ``seq_id - 1`` into its ``sequence``. Categories
   (``seq_relation``): ``identical``; ``rbmrb_in_trizod`` / ``trizod_in_rbmrb``
   (exact substring, first occurrence, ``seq_offset`` = TriZOD index of rBMRB index 0,
   ``seq_substring_ambiguous`` when it occurs more than once); ``aligned`` (global
   alignment with free end gaps, match +2 / mismatch -1 / gap -2, only identical
   columns are mapped; accepted when identical columns >= 80 % of the shorter
   sequence and >= 90 % of aligned columns); otherwise ``sequence_mismatch`` and the
   list is unmatched.

5. **Content check.** For atoms H, N, CA, CB, C the rBMRB raw value (``noref``; for a
   key absent from noref, the lacs value minus its offset, else the panav value
   minus its offset) is compared three ways; ``exact`` = |diff| < 1e-4 ppm.
   (a) ``snap_*``: against every assigned-shift list of the snapshot file, read as
   makeshift reads it (all rows, ``Seq_ID`` index, duplicates averaged).
   ``snap_order_ok`` = the k-th list reproduces as many values exactly as the best
   list (> 0) - the direct test of the k -> st_id rule, independent of TriZOD.
   (b) ``content_list_*``: against the TriZOD list = mean over the list's chains
   (cross-assembly mean, like rBMRB); ``content_best_st_id`` is the TriZOD list that
   reproduces most values, ``order_content_agree`` whether the k-th list ties it.
   (c) ``content_*`` (no ``list``): against the single representative chain; lower
   than (b) exactly where assemblies carry different values.

6. **Atoms and Gly HA.** Atoms H, N, CA, CB, C, HA. rBMRB: ``H`` is ``Atom_ID == 'H'``
   exactly; every notebook keeps ``Atom_ID`` in {H, HA, N, CA, CB, C} or matching
   ``^HA``, renames ``HA2``/``HA3`` to ``HA`` and then takes the mean of all rows per
   ``(Seq_ID, Atom_ID)`` - so the Gly HA is the mean of HA2 and HA3 (and of any
   duplicate row). Only the PANAV files carry HA, and PANAV fits no HA offset
   (offset keys N, CA, CB, C only), so rBMRB HA is the raw mean. TriZOD side mirrors
   it: ``atom_id`` ``H`` for H; ``HA``, ``HA2`` and ``HA3`` pooled as ``HA`` and
   averaged per residue (TriZOD's scorer averages degenerate partners into the HA slot
   too); duplicate rows of any atom averaged. ``tz_n_rows`` counts the pooled rows,
   ``tz_amb_max`` is the largest ambiguity code among them.

7. **rBMRB masks.** noref: value null where the BMRB 5-SD outlier mask
   (makeshift ``_BMRB_STATS``) fired. lacs: null where outlier or the atom's offset
   was not fitted. panav: null where the atom's offset was not fitted (all residues)
   or the shift is PANAV deviant/suspicious (``rb_panav_flag`` true). ``rb_*_mask`` is
   the file's own mask list.

8. **Offset sign.** rBMRB: corrected = raw + offset (``rbmrb_<m>_add_<A>_ppm``, as in
   the files). TriZOD: corrected = raw - offset. ``rbmrb_<m>_sub_<A>_ppm`` =
   -``rbmrb_<m>_add_<A>_ppm`` is in TriZOD's convention and directly comparable with
   ``tz_lacs_off_<A>_ppm`` and ``tz_total_off_<A>_ppm``. A lacs atom absent from the
   offset dict (not fitted) and a panav offset ``None`` are null. LACS fits one 13C
   offset (CA and CB carry the same number).

Outputs (``match/``): ``lists.parquet`` (one row per rBMRB key), ``residues.parquet``
(one row per key, rBMRB residue, atom with any value on either side, or a PANAV
flag), ``summary.json`` (every count printed).

The run behind the paper (``data/interim/rbmrb-compare-2026-12-03b``, dataset
v0.4.3) matched 7,702 noref lists. :func:`content_flag` labels 7,695 of them
``exact``, 3 ``snapshot_differs``, 2 ``rbmrb_empty`` and 2 ``assembly_pooling``
(``summary.json``: ``lists_matched``, ``content_flag``). ``analyse_corrected.py``
leaves the ``snapshot_differs`` lists out of the rescoring with rBMRB's offsets.
"""

from __future__ import annotations

import json
import sys
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pynmrstar
from rbmrb_common import MATCH as OUT
from rbmrb_common import RB_DIR, REL, SNAP, log, parse_args

from trizod.dataset.release_info import DISORDER_CUT, ORDERED_CUT
from trizod.offsets import lacs_off_ppm_col, off_sigma_col, total_off_ppm_col

VARIANTS = ["noref_v1", "lacs_v1", "lacs_v2", "panav_v1", "panav_v2"]
ATOMS = ["H", "N", "CA", "CB", "C", "HA"]
CONTENT_ATOMS = ["H", "N", "CA", "CB", "C"]
OFF_ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]  # TriZOD offset columns
RB_OFF_ATOMS = ["C", "CA", "CB", "H", "N"]
EXACT_TOL = 1e-4  # ppm: rule 5's "exact"
# fields of the chosen TriZOD chain copied into lists.parquet as tz_<name>: labels as
# they are, sample conditions with NaN as None
TZ_LABEL_COLS = (
    "entity_id",
    "entity_assem_id",
    "split",
    "train_tier",
    "pool_tier",
    "physical_state",
    "exp_method_subtype",
    "sample_state_evidence",
    "label_tier_source",
    "sequence_group",
)
TZ_CONDITION_COLS = (
    "ph",
    "temperature",
    "ionic_strength",
    "total_bbshifts",
    "n_scored",
    "length",
    "n_entities",
    "n_copies",
    "is_bound",
    "cosolvent_evidence",
    "membrane_mimetic_sample",
    "temperature_placeholder",
)

SUMMARY: dict = {}


# --------------------------------------------------------------------------------
# 1. rBMRB JSON
# --------------------------------------------------------------------------------
def parse_key(s: str) -> tuple[str, int]:
    """rBMRB ``entry_ID`` (``bmr<ID>_<k>`` or ``<ID>_<k>``) -> ``(entry_id, k)`` (rule 1)."""
    s = s.removeprefix("bmr")
    e, k = s.rsplit("_", 1)
    return e, int(k)


def _arr(v) -> np.ndarray:
    """A JSON list as a float array, None as NaN."""
    return np.array([np.nan if x is None else x for x in v], dtype=float)


def load_variant(name: str) -> dict:
    """One rBMRB JSON file as ``{(entry_id, k): record}``.

    A record holds ``row`` (the JSON row index), ``seq``, one float array per atom
    (indexed by Seq_ID - 1, NaN = no value), the ``<atom>_mask`` / ``<atom>_flag``
    boolean arrays and the ``offset`` dict, each where the file has the column.
    """
    d = json.loads((RB_DIR / f"bmrb_cs_data_withoffset_{name}.json").read_text())
    atoms = [a for a in ATOMS if a in d]
    out = {}
    for row, eid in d["entry_ID"].items():
        key = parse_key(eid)
        assert key not in out, f"duplicate key {key} in {name}"
        rec = {"row": int(row)}
        if "sequence" in d:
            rec["seq"] = d["sequence"][row]
        for a in atoms:
            rec[a] = _arr(d[a][row])
        for a in ATOMS:
            if f"{a}_mask" in d:
                rec[f"{a}_mask"] = np.array(d[f"{a}_mask"][row], dtype=bool)
            if f"{a}_flag" in d:
                rec[f"{a}_flag"] = np.array(d[f"{a}_flag"][row], dtype=bool)
        if "offset" in d:
            rec["offset"] = d["offset"][row]
        out[key] = rec
    del d
    return out


def load_rbmrb() -> dict[str, dict]:
    """Every rBMRB variant (``VARIANTS`` and the flags-only file) as ``{variant:
    load_variant(variant)}``, with the cross-variant checks of rule 1 logged and stored
    in SUMMARY."""
    rb = {}
    for v in VARIANTS + ["panav_v2_flags_only"]:
        rb[v] = load_variant(v)
        log(f"[1] rBMRB {v}: {len(rb[v]):,} keys")
    SUMMARY["rbmrb_keys"] = {v: len(rb[v]) for v in rb}
    chk = _consistency_counts(rb)
    SUMMARY["rbmrb_consistency"] = dict(sorted(chk.items()))
    for k, n in sorted(chk.items()):
        log(f"    check {k}: {n:,}")
    return rb


def _consistency_counts(rb: dict[str, dict]) -> Counter:
    """Counts of the checks across variants: same row index and sequence as noref, v2
    identical to v1, the flags-only file identical to panav_v1, mask == non-null value."""
    chk = Counter()
    for v in VARIANTS[1:]:
        for key, rec in rb[v].items():
            ref = rb["noref_v1"].get(key)
            if ref is None:
                chk[f"{v}_not_in_noref"] += 1
                continue
            chk[f"{v}_row_equal"] += rec["row"] == ref["row"]
            chk[f"{v}_seq_equal"] += rec["seq"] == ref["seq"]
    for v1, v2 in [("lacs_v1", "lacs_v2"), ("panav_v1", "panav_v2")]:
        a1 = [a for a in ATOMS if a in next(iter(rb[v1].values()))]
        for key, rec in rb[v2].items():
            r1 = rb[v1].get(key)
            if r1 is None:
                chk[f"{v2}_not_in_{v1}"] += 1
                continue
            same = all(np.array_equal(rec[a], r1[a], equal_nan=True) for a in a1)
            same &= json.dumps(rec["offset"], sort_keys=True) == json.dumps(
                r1["offset"], sort_keys=True
            )
            chk[f"{v2}_identical_to_{v1}"] += same
    for key, rec in rb["panav_v2_flags_only"].items():
        r1 = rb["panav_v1"].get(key)
        if r1 is None:
            chk["flags_only_not_in_panav_v1"] += 1
            continue
        chk["flags_only_identical_to_panav_v1"] += all(
            np.array_equal(rec[f"{a}_flag"], r1[f"{a}_flag"]) for a in ATOMS
        )
    # mask == non-null value?
    for v in VARIANTS:
        for rec in rb[v].values():
            for a in ATOMS:
                if a in rec and f"{a}_mask" in rec:
                    chk[f"{v}_mask_eq_notnull"] += np.array_equal(
                        rec[f"{a}_mask"], ~np.isnan(rec[a])
                    )
                    chk[f"{v}_mask_checked"] += 1
    return chk


# --------------------------------------------------------------------------------
# 2. snapshot: k -> st_id
# --------------------------------------------------------------------------------
def _strip(s) -> str | None:
    """``s`` without any whitespace (a multi-line one-letter sequence), None as None."""
    if s is None:
        return None
    return "".join(str(s).split())


def snapshot_info(entry_id: str) -> dict:
    """One snapshot entry as rule 2 reads it.

    ``status`` (``ok``, ``entry_not_in_snapshot`` or ``snapshot_parse_error``); when ok,
    ``lists`` (every assigned_chemical_shifts saveframe in file order, with its
    framecode, st_id, row count and the raw ``(Seq_ID, Atom_ID, Val)`` arrays of the
    content atoms), ``dup_framecode``, ``n_entity_frames`` and the first entity's ID
    and whitespace-free sequence.
    """
    f = SNAP / f"bmr{entry_id}" / f"bmr{entry_id}_3.str"
    if not f.exists():
        return {"status": "entry_not_in_snapshot"}
    try:
        ent = pynmrstar.Entry.from_file(str(f))
    except Exception as exc:  # any parse failure is recorded as the entry's status
        return {"status": "snapshot_parse_error", "error": repr(exc)}
    lists = []
    for sf in ent.frame_list:
        if sf.category != "assigned_chemical_shifts":
            continue
        sid = sf.get_tag("ID")
        n_cs = 0
        sq, at, vl = [], [], []
        for lp in sf.loops:
            if lp.category.lower() != "_atom_chem_shift":
                continue
            n_cs += len(lp.data)
            tags = [t.lower() for t in lp.tags]
            if not all(t in tags for t in ("seq_id", "atom_id", "val")):
                continue
            for s_, a_, v_ in lp.get_tag(["Seq_ID", "Atom_ID", "Val"]):
                if a_ not in CONTENT_ATOMS:
                    continue
                try:
                    sq.append(int(s_))
                    vl.append(float(v_))
                except (TypeError, ValueError):
                    continue
                at.append(a_)
        lists.append(
            {
                "framecode": sf.name,
                "st_id": str(sid[0]) if sid else None,
                "n_atom_chem_shift_rows": n_cs,
                # raw (Seq_ID, Atom_ID, Val) of the content atoms, as makeshift reads them
                "cs": (
                    np.array(sq, dtype=np.int64),
                    np.array(at, dtype=object),
                    np.array(vl, dtype=float),
                ),
            }
        )
    ents = [sf for sf in ent.frame_list if sf.category == "entity"]
    first = ents[0] if ents else None
    fe_id = first.get_tag("ID") if first else []
    fe_seq = first.get_tag("Polymer_seq_one_letter_code") if first else []
    fcs = [x["framecode"] for x in lists]
    return {
        "status": "ok",
        "lists": lists,
        "dup_framecode": len(set(fcs)) != len(fcs),
        "n_entity_frames": len(ents),
        "first_entity_id": str(fe_id[0]) if fe_id else None,
        "first_entity_seq": _strip(fe_seq[0]) if fe_seq else None,
    }


# --------------------------------------------------------------------------------
# 4. sequence alignment
# --------------------------------------------------------------------------------
def _nw_free_ends(a: str, b: str, match=2, mismatch=-1, gap=-2):
    """Global alignment, end gaps free. Returns list of (i, j) aligned columns."""
    n, m = len(a), len(b)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    T = np.zeros((n + 1, m + 1), dtype=np.int8)  # 0 diag, 1 up, 2 left
    T[1:, 0] = 1
    T[0, 1:] = 2
    bb = np.frombuffer(b.encode(), dtype=np.uint8)
    for i in range(1, n + 1):
        s = np.where(bb == ord(a[i - 1]), match, mismatch)
        diag = H[i - 1, :-1] + s
        up = H[i - 1, 1:] + gap
        row = H[i]
        trow = T[i]
        for j in range(1, m + 1):
            d, u, lft = diag[j - 1], up[j - 1], row[j - 1] + gap
            if d >= u and d >= lft:
                row[j], trow[j] = d, 0
            elif u >= lft:
                row[j], trow[j] = u, 1
            else:
                row[j], trow[j] = lft, 2
    # free end gaps: best cell in last row or last column
    i_best = int(np.argmax(H[:, m]))
    j_best = int(np.argmax(H[n, :]))
    if H[i_best, m] >= H[n, j_best]:
        i, j = i_best, m
    else:
        i, j = n, j_best
    cols = []
    while i > 0 and j > 0:
        t = T[i, j]
        if t == 0:
            cols.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif t == 1:
            i -= 1
        else:
            j -= 1
    return cols[::-1]


_ALIGN_CACHE: dict = {}


def map_positions(r: str, t: str) -> dict:
    """rBMRB index -> TriZOD index (0-based), -1 where unmapped (rule 4).

    Returns ``map`` (int64 array over ``r``) with ``relation``, ``offset`` (TriZOD index
    of rBMRB index 0; the most common one for ``aligned``), ``ambiguous``,
    ``n_mismatch``, ``n_ident`` and ``identity`` (identical mapped residues over
    ``len(r)``). Memoised per sequence pair.
    """
    ck = (r, t)
    if ck in _ALIGN_CACHE:
        return _ALIGN_CACHE[ck]
    L = len(r)
    res = {
        "relation": None,
        "offset": None,
        "ambiguous": False,
        "n_mismatch": 0,
        "n_ident": 0,
        "identity": np.nan,
    }
    m = np.full(L, -1, dtype=np.int64)
    if r == t:
        m[:] = np.arange(L)
        res.update(relation="identical", offset=0)
    elif r in t:
        off = t.find(r)
        m[:] = np.arange(L) + off
        res.update(
            relation="rbmrb_in_trizod", offset=off, ambiguous=t.find(r, off + 1) >= 0
        )
    elif t in r:
        off = r.find(t)
        m[off : off + len(t)] = np.arange(len(t))
        res.update(
            relation="trizod_in_rbmrb", offset=-off, ambiguous=r.find(t, off + 1) >= 0
        )
    else:
        cols = _nw_free_ends(r, t)
        ident = [(i, j) for i, j in cols if r[i] == t[j]]
        n_id, n_al = len(ident), len(cols)
        ok = n_id >= 0.8 * min(L, len(t)) and n_al > 0 and n_id >= 0.9 * n_al
        res.update(
            relation="aligned" if ok else "sequence_mismatch", n_mismatch=n_al - n_id
        )
        if ok:
            for i, j in ident:
                m[i] = j
            offs = Counter(j - i for i, j in ident)
            res["offset"] = offs.most_common(1)[0][0]
    res["n_ident"] = int(sum(1 for i in range(L) if m[i] >= 0 and r[i] == t[m[i]]))
    res["identity"] = res["n_ident"] / L if L else np.nan
    res["map"] = m
    _ALIGN_CACHE[ck] = res
    return res


# --------------------------------------------------------------------------------
# 3. TriZOD tables
# --------------------------------------------------------------------------------
DS_COLS = (
    [
        "id",
        "entry_id",
        "st_id",
        "entity_id",
        "entity_assem_id",
        "sequence",
        "length",
        "gscores",
        "zscores",
        "k",
        "mask",
        "n_scored",
        "split",
        "train_tier",
        "pool_tier",
        "ph",
        "temperature",
        "ionic_strength",
        "total_bbshifts",
        "physical_state",
        "n_entities",
        "n_copies",
        "is_bound",
        "exp_method_subtype",
        "sample_state_evidence",
        "cosolvent_evidence",
        "membrane_mimetic_sample",
        "label_tier_source",
        "sequence_group",
        "temperature_placeholder",
    ]
    + [lacs_off_ppm_col(a) for a in OFF_ATOMS]
    + [off_sigma_col(a) for a in OFF_ATOMS]
    + [total_off_ppm_col(a) for a in OFF_ATOMS]
)


def load_trizod_shifts(chain_ids: list[str]) -> pd.DataFrame:
    """The release's shift rows of ``chain_ids`` pooled per (chain, residue, atom), rule 6:
    HA2/HA3 counted as HA, duplicate rows averaged (``n_rows`` rows pooled, ``amb_max``
    the largest ambiguity code, ``far_outlier_any`` any far outlier)."""
    tz_atoms = ["H", "N", "CA", "CB", "C", "HA", "HA2", "HA3"]
    t = pq.read_table(
        REL / "trizod_shifts.parquet",
        columns=[
            "id",
            "seq_id",
            "comp_id",
            "atom_id",
            "val_ppm",
            "val_err_ppm",
            "ambiguity_code",
            "val_corrected_ppm",
            "offset_applied_ppm",
            "offset_source",
            "mad_z",
            "is_far_outlier",
        ],
        filters=[("atom_id", "in", tz_atoms)],
    )
    t = t.filter(pc.is_in(t["id"], value_set=pa.array(sorted(set(chain_ids)))))
    df = t.to_pandas()
    log(
        f"[3] TriZOD shift rows read (atoms {tz_atoms}, chains of rBMRB entries): {len(df):,}"
    )
    SUMMARY["trizod_shift_rows_read"] = len(df)
    df["atom"] = df["atom_id"].replace({"HA2": "HA", "HA3": "HA"})
    df["is_far_outlier"] = df["is_far_outlier"].astype("boolean")
    g = df.groupby(["id", "seq_id", "atom"], sort=True, observed=True)
    agg = g.agg(
        comp_id=("comp_id", "first"),
        val_ppm=("val_ppm", "mean"),
        val_err_ppm=("val_err_ppm", "mean"),
        val_corrected_ppm=("val_corrected_ppm", "mean"),
        offset_applied_ppm=("offset_applied_ppm", "mean"),
        offset_source=("offset_source", "first"),
        amb_max=("ambiguity_code", "max"),
        mad_z=("mad_z", "mean"),
        far_outlier_any=("is_far_outlier", "max"),
        n_rows=("val_ppm", "size"),
        val_ppm_min=("val_ppm", "min"),
        val_ppm_max=("val_ppm", "max"),
    ).reset_index()
    log(
        f"[3] TriZOD (chain, residue, atom) cells after pooling HA2/HA3 + duplicates: {len(agg):,}"
    )
    SUMMARY["trizod_cells"] = len(agg)
    SUMMARY["trizod_cells_pooled_gt1"] = int((agg["n_rows"] > 1).sum())
    return agg


class TzShifts:
    """Dense per-chain, per-atom access to the pooled TriZOD shift cells."""

    FIELDS = [
        "val_ppm",
        "val_err_ppm",
        "val_corrected_ppm",
        "offset_applied_ppm",
        "amb_max",
        "mad_z",
        "n_rows",
    ]

    def __init__(self, agg: pd.DataFrame, seqlen: dict[str, int]):
        self.agg = agg
        self.seqlen = seqlen
        ids = agg["id"].to_numpy()
        brk = np.flatnonzero(ids[1:] != ids[:-1]) + 1
        starts = np.r_[0, brk]
        ends = np.r_[brk, len(ids)]
        self.span = {ids[s]: (s, e) for s, e in zip(starts, ends)} if len(ids) else {}
        self.seq_id = agg["seq_id"].to_numpy()
        self.atom = agg["atom"].to_numpy()
        self.cols = {
            f: agg[f].to_numpy(dtype=float, na_value=np.nan) for f in self.FIELDS
        }
        self.comp = agg["comp_id"].to_numpy()
        self.src = agg["offset_source"].to_numpy()
        self.far = agg["far_outlier_any"].to_numpy(dtype=float, na_value=np.nan)
        self._cache: dict = {}

    def dense(self, cid: str, atom: str, field: str = "val_ppm") -> np.ndarray:
        """``field`` of ``atom`` over chain ``cid``, indexed by seq_id - 1 (NaN, or None
        for the object fields ``comp`` and ``src``, where the chain has no value)."""
        ck = (cid, atom, field)
        if ck in self._cache:
            return self._cache[ck]
        L = self.seqlen[cid]
        if field in ("comp", "src"):
            out = np.full(L, None, dtype=object)
        else:
            out = np.full(L, np.nan)
        sp = self.span.get(cid)
        if sp is not None:
            s, e = sp
            sel = np.arange(s, e)[self.atom[s:e] == atom]
            idx = self.seq_id[sel] - 1
            ok = (idx >= 0) & (idx < L)
            src = {"comp": self.comp, "src": self.src, "far": self.far}.get(field)
            src = self.cols[field] if src is None else src
            out[idx[ok]] = src[sel[ok]]
        if field == "val_ppm":
            self._cache[ck] = out
        return out


# --------------------------------------------------------------------------------
# content check
# --------------------------------------------------------------------------------
def rb_raw(rbrec: dict) -> dict[str, np.ndarray]:
    """Best available rBMRB raw (deposited, outlier-masked) value per content atom."""
    out = {}
    if rbrec.get("noref") is not None:
        for a in CONTENT_ATOMS:
            out[a] = rbrec["noref"][a]
        out["_source"] = "noref"
        return out
    for m in ("lacs", "panav"):
        r = rbrec.get(m)
        if r is None:
            continue
        for a in CONTENT_ATOMS:
            off = r["offset"].get(a)
            out[a] = r[a] - off if off is not None else r[a]
        out["_source"] = m
        return out
    return {}


def _compare(raw: dict, getter, m: np.ndarray) -> dict:
    """Compare rBMRB raw arrays with values getter(atom)[tz index] through map m."""
    n_pairs = n_exact = n_rb = 0
    diffs = []
    for a in CONTENT_ATOMS:
        rv = raw.get(a)
        if rv is None:
            continue
        has = ~np.isnan(rv)
        n_rb += int(has.sum())
        mapped = has & (m >= 0)
        if not mapped.any():
            continue
        tv = getter(a)[m[mapped]]
        both = ~np.isnan(tv)
        d = np.abs(rv[mapped][both] - tv[both])
        n_pairs += int(both.sum())
        n_exact += int((d < EXACT_TOL).sum())
        diffs.append(d)
    d = np.concatenate(diffs) if diffs else np.array([])
    return {
        "n_rb": n_rb,
        "n_pairs": n_pairs,
        "n_exact": n_exact,
        "frac_exact_of_rb": n_exact / n_rb if n_rb else np.nan,
        "median_absdiff": float(np.median(d)) if len(d) else np.nan,
        "max_absdiff": float(d.max()) if len(d) else np.nan,
    }


def content_match(
    raw: dict, rseq: str, cids: list[str], tseq: str, tz: TzShifts
) -> dict:
    """Content check against one TriZOD chain, or the mean over several chains of one
    list (same sequence ``tseq``), which mirrors rBMRB's cross-assembly averaging."""
    mp = map_positions(rseq, tseq)

    def getter(a):
        if len(cids) == 1:
            return tz.dense(cids[0], a)
        st = np.vstack([tz.dense(c, a) for c in cids])
        fin = np.isfinite(st)
        out = np.full(st.shape[1], np.nan)
        cnt = fin.sum(0)
        out[cnt > 0] = np.where(fin, st, 0).sum(0)[cnt > 0] / cnt[cnt > 0]
        return out

    res = _compare(raw, getter, mp["map"])
    res["relation"] = mp["relation"]
    return res


def snapshot_content(raw: dict, rseq: str, lst: dict) -> dict:
    """Content check against the snapshot list itself, read as makeshift reads it:
    every (Seq_ID, Atom_ID) row of the list, duplicates averaged, index Seq_ID - 1."""
    sq, at, vl = lst["cs"]
    L = len(rseq)
    dense = {}
    for a in CONTENT_ATOMS:
        sel = (at == a) & (sq >= 1) & (sq <= L)
        acc = np.zeros(L)
        cnt = np.zeros(L)
        np.add.at(acc, sq[sel] - 1, vl[sel])
        np.add.at(cnt, sq[sel] - 1, 1)
        out = np.full(L, np.nan)
        out[cnt > 0] = acc[cnt > 0] / cnt[cnt > 0]
        dense[a] = out
    return _compare(raw, lambda a: dense[a], np.arange(L))


# --------------------------------------------------------------------------------
# one row of lists.parquet per rBMRB key
# --------------------------------------------------------------------------------
def union_keys(rb: dict[str, dict]) -> tuple[list[tuple[str, int]], list[str]]:
    """The union of the keys over VARIANTS in a deterministic order (entry ID, then k),
    and the distinct entries ordered by ID; both logged and counted in SUMMARY."""
    keys = sorted(
        set().union(*[set(rb[v]) for v in VARIANTS]), key=lambda x: (int(x[0]), x[1])
    )
    only = [k for k in keys if k not in rb["noref_v1"]]
    log(
        f"[1] union of keys over {VARIANTS}: {len(keys):,} ({len(only)} not in noref_v1)"
    )
    SUMMARY["keys_union"] = len(keys)
    SUMMARY["keys_not_in_noref"] = len(only)
    SUMMARY["keys_not_in_noref_list"] = [f"{e}_{k}" for e, k in only]
    entries = sorted({e for e, _ in keys}, key=int)
    log(
        f"[1] distinct rBMRB entries: {len(entries):,}; max BMRB ID {max(map(int, entries))}"
    )
    SUMMARY["rbmrb_entries"] = len(entries)
    SUMMARY["rbmrb_max_entry_id"] = max(map(int, entries))
    return keys, entries


def read_snapshot(entries: list[str]) -> dict[str, dict]:
    """``{entry_id: snapshot_info(entry_id)}`` (rule 2), with the status counts logged
    and stored in SUMMARY."""
    snap = {}
    for i, e in enumerate(entries):
        snap[e] = snapshot_info(e)
        if (i + 1) % 1000 == 0:
            log(f"    parsed {i + 1:,}/{len(entries):,} snapshot files")
    st_counts = Counter(v["status"] for v in snap.values())
    log(f"[2] snapshot entries by status: {dict(st_counts)}")
    SUMMARY["snapshot_entry_status"] = dict(st_counts)
    SUMMARY["snapshot_dup_framecode_entries"] = sum(
        1 for v in snap.values() if v.get("dup_framecode")
    )
    return snap


def _rbmrb_records(rb: dict[str, dict], key: tuple[str, int]) -> tuple[dict, dict]:
    """The v1 record of ``key`` per method (None where the method has none), and the
    first record of any variant (the source of the sequence and the row index)."""
    rbrec = {
        "noref": rb["noref_v1"].get(key),
        "lacs": rb["lacs_v1"].get(key),
        "panav": rb["panav_v1"].get(key),
    }
    any_rec = next(
        r
        for r in (
            rbrec["noref"],
            rbrec["lacs"],
            rbrec["panav"],
            rb["lacs_v2"].get(key),
            rb["panav_v2"].get(key),
        )
        if r is not None
    )
    return rbrec, any_rec


def _add_rbmrb_fields(row: dict, rbrec: dict) -> None:
    """rBMRB's side of a list: value counts per method and atom, PANAV flag counts, and
    the LACS and PANAV offsets in both sign conventions (rule 8)."""
    for m in ("noref", "lacs", "panav"):
        r = rbrec[m]
        for a in ATOMS:
            row[f"n_rb_{m}_{a}"] = (
                int((~np.isnan(r[a])).sum()) if r is not None and a in r else 0
            )
        if m == "panav":
            for a in ATOMS:
                row[f"n_rb_panav_flag_{a}"] = (
                    int(r[f"{a}_flag"].sum()) if r is not None else 0
                )
    for m in ("lacs", "panav"):
        r = rbrec[m]
        for a in RB_OFF_ATOMS:
            off = None if r is None else r["offset"].get(a)
            row[f"rbmrb_{m}_add_{a}_ppm"] = np.nan if off is None else float(off)
            row[f"rbmrb_{m}_sub_{a}_ppm"] = np.nan if off is None else -float(off)
        row[f"rbmrb_{m}_fitted_atoms"] = (
            None
            if r is None
            else ",".join(sorted(a for a, x in r["offset"].items() if x is not None))
        )


def _add_snapshot_fields(row: dict, s: dict, k: int, rseq: str) -> str:
    """The snapshot entry ``s`` and its k-th list (rule 2: ``st_id``, ``framecode``);
    returns the list's status so far (``list_index_out_of_range`` when the entry has
    fewer than k lists)."""
    status = s["status"]
    row.update(
        snapshot_status=status,
        snapshot_n_lists=None,
        framecode=None,
        st_id=None,
        snapshot_list_n_rows=None,
        snapshot_n_entity_frames=None,
        snapshot_first_entity_id=None,
        snapshot_seq_equal=None,
        snapshot_dup_framecode=None,
    )
    if status == "ok":
        row.update(
            snapshot_n_lists=len(s["lists"]),
            snapshot_n_entity_frames=s["n_entity_frames"],
            snapshot_first_entity_id=s["first_entity_id"],
            snapshot_seq_equal=s["first_entity_seq"] == rseq,
            snapshot_dup_framecode=s["dup_framecode"],
        )
        if k > len(s["lists"]):
            status = "list_index_out_of_range"
        else:
            li = s["lists"][k - 1]
            row.update(
                framecode=li["framecode"],
                st_id=li["st_id"],
                snapshot_list_n_rows=li["n_atom_chem_shift_rows"],
            )
    return status


def _add_snapshot_content(row: dict, s: dict, raw: dict, rseq: str, k: int) -> None:
    """Content check (a) of rule 5: rBMRB raw vs every assigned-shift list of the
    snapshot file; ``snap_order_ok`` tests the k -> st_id rule."""
    snap_cm = []
    if s["status"] == "ok" and raw:
        snap_cm = [snapshot_content(raw, rseq, li) for li in s["lists"]]
    if snap_cm and k <= len(snap_cm):
        nx = [c["n_exact"] for c in snap_cm]
        best_n = max(nx)
        row.update(
            snap_k_n_rb=snap_cm[k - 1]["n_rb"],
            snap_k_n_pairs=snap_cm[k - 1]["n_pairs"],
            snap_k_n_exact=snap_cm[k - 1]["n_exact"],
            snap_k_frac_exact=snap_cm[k - 1]["frac_exact_of_rb"],
            snap_best_k=int(np.argmax(nx)) + 1,
            snap_best_n_exact=best_n,
            snap_n_lists_tied_best=int(sum(1 for x in nx if x == best_n)),
            snap_order_ok=None if best_n == 0 else snap_cm[k - 1]["n_exact"] == best_n,
        )
    else:
        row.update(
            snap_k_n_rb=None,
            snap_k_n_pairs=None,
            snap_k_n_exact=None,
            snap_k_frac_exact=np.nan,
            snap_best_k=None,
            snap_best_n_exact=None,
            snap_n_lists_tied_best=None,
            snap_order_ok=None,
        )


def _add_trizod_content(
    row: dict,
    e: str,
    raw: dict,
    rseq: str,
    ds_rel_by_entry: dict,
    tseq_of: dict,
    tz: TzShifts,
) -> dict:
    """Content checks (b) and (c) of rule 5 against every TriZOD chain of entry ``e``
    and every list (mean over the list's chains that share its first chain's sequence).
    The best and the k-th list go into ``row``; the per-chain results are returned (the
    representative is chosen from them)."""
    cm_all = {}
    cm_list = {}
    if e in ds_rel_by_entry and raw:
        g_e = ds_rel_by_entry[e]
        for cid in g_e["id"]:
            cm_all[cid] = content_match(raw, rseq, [cid], tseq_of[cid], tz)
        for st, g_l in g_e.groupby("st_id", sort=True):
            ids_l = sorted(g_l["id"])
            t0 = tseq_of[ids_l[0]]
            ids_l = [c for c in ids_l if tseq_of[c] == t0]
            cm_list[st] = content_match(raw, rseq, ids_l, t0, tz)
    if cm_list:
        # most exact pairs, then fewest compared pairs; ties -> smallest st_id
        best = sorted(
            sorted(cm_list, key=lambda x: (len(x), x)),
            key=lambda c: (cm_list[c]["n_exact"], -cm_list[c]["n_pairs"]),
            reverse=True,
        )[0]
        row["content_best_st_id"] = best
        row["content_best_n_exact"] = cm_list[best]["n_exact"]
        row["content_best_frac_exact"] = cm_list[best]["frac_exact_of_rb"]
        kk = cm_list.get(row["st_id"])
        row["content_list_n_exact"] = None if kk is None else kk["n_exact"]
        row["content_list_frac_exact"] = (
            np.nan if kk is None else kk["frac_exact_of_rb"]
        )
        row["content_list_median_absdiff"] = (
            np.nan if kk is None else kk["median_absdiff"]
        )
        row["content_list_max_absdiff"] = np.nan if kk is None else kk["max_absdiff"]
        row["order_content_agree"] = (
            None
            if kk is None or cm_list[best]["n_exact"] == 0
            else bool(kk["n_exact"] == cm_list[best]["n_exact"])
        )
    else:
        row.update(
            content_best_st_id=None,
            content_best_n_exact=None,
            content_best_frac_exact=np.nan,
            content_list_n_exact=None,
            content_list_frac_exact=np.nan,
            content_list_median_absdiff=np.nan,
            content_list_max_absdiff=np.nan,
            order_content_agree=None,
        )
    row["trizod_entry_n_chains"] = len(cm_all)
    row["trizod_entry_n_lists"] = (
        ds_rel_by_entry[e]["st_id"].nunique() if e in ds_rel_by_entry else 0
    )
    return cm_all


def _add_chosen_chain_fields(
    row: dict, rr: pd.Series, tseq: str, mp: dict, cm: dict, L: int
) -> None:
    """The representative chain ``rr``: sequence relation (rule 4), content check (c),
    its labels, conditions and offsets (``tz_*``) and G summaries; ``L`` is the rBMRB
    sequence length."""
    row.update(
        trizod_sequence=tseq,
        trizod_length=len(tseq),
        seq_relation=mp["relation"],
        seq_offset=mp["offset"],
        seq_substring_ambiguous=mp["ambiguous"],
        seq_n_mapped_identical=mp["n_ident"],
        seq_identity_over_rbmrb=mp["identity"],
        seq_n_mismatch_aligned=mp["n_mismatch"],
        content_n_rb=cm.get("n_rb"),
        content_n_pairs=cm.get("n_pairs"),
        content_n_exact=cm.get("n_exact"),
        content_frac_exact=cm.get("frac_exact_of_rb", np.nan),
        content_median_absdiff=cm.get("median_absdiff", np.nan),
        content_max_absdiff=cm.get("max_absdiff", np.nan),
    )
    for c in TZ_LABEL_COLS:
        row[f"tz_{c}"] = rr[c]
    for c in TZ_CONDITION_COLS:
        v = rr[c]
        row[f"tz_{c}"] = (
            None if v is None or (isinstance(v, float) and np.isnan(v)) else v
        )
    for a in OFF_ATOMS:
        for c in (lacs_off_ppm_col(a), off_sigma_col(a), total_off_ppm_col(a)):
            v = rr[c]
            row[f"tz_{c}"] = np.nan if v is None else float(v)
    g = np.asarray(rr["gscores"], dtype=float)
    row["tz_mean_g"] = float(np.nanmean(g)) if np.isfinite(g).any() else np.nan
    sc = g[np.isfinite(g)]
    row["tz_frac_disordered"] = (
        float((sc >= DISORDER_CUT).mean()) if len(sc) else np.nan
    )
    row["tz_frac_ordered"] = float((sc < ORDERED_CUT).mean()) if len(sc) else np.nan
    # mean G over rBMRB-mapped residues only
    m = mp["map"]
    gm = np.full(L, np.nan)
    gm[m >= 0] = g[m[m >= 0]]
    row["tz_mean_g_on_rbmrb"] = (
        float(np.nanmean(gm)) if np.isfinite(gm).any() else np.nan
    )


def _to_nullable_bool(df: pd.DataFrame) -> None:
    """Arrow-friendly dtypes, in place: an object column whose values (nulls aside) are
    all booleans becomes pandas' nullable ``boolean``."""
    for c in df.columns:
        if df[c].dtype == object:
            vals = df[c].dropna()
            if len(vals) and all(isinstance(x, (bool, np.bool_)) for x in vals):
                df[c] = df[c].astype("boolean")


# --------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------
def main() -> int:
    parse_args(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    rb = load_rbmrb()
    keys, entries = union_keys(rb)
    snap = read_snapshot(entries)

    # ---- 3. TriZOD dataset
    ds = pq.read_table(REL / "trizod_dataset.parquet", columns=DS_COLS).to_pandas()
    log(f"[3] TriZOD chains in release: {len(ds):,}")
    # dict(groupby) would fail: dict() takes GroupBy.keys (an attribute) for a mapping
    ds_by_list = {k: g for k, g in ds.groupby(["entry_id", "st_id"], sort=True)}  # noqa: C416
    ds_entries = set(ds["entry_id"])
    ent_set = set(entries)
    ds_rel = ds[ds["entry_id"].isin(ent_set)]
    ds_rel_by_entry = {k: g for k, g in ds_rel.groupby("entry_id", sort=True)}  # noqa: C416
    seqlen = dict(zip(ds["id"], ds["sequence"].str.len()))
    tseq_of = dict(zip(ds["id"], ds["sequence"]))
    ds_idx = ds.set_index("id")
    tz = TzShifts(load_trizod_shifts(list(ds_rel["id"])), seqlen)

    # ---- per key
    list_rows = []
    res_parts = []
    status_counter = Counter()
    for e, k in keys:
        rbrec, any_rec = _rbmrb_records(rb, (e, k))
        rseq = any_rec["seq"]
        L = len(rseq)
        row = {
            "key": f"{e}_{k}",
            "entry_id": e,
            "k": k,
            "rbmrb_row": any_rec["row"],
            **{f"in_{v}": (e, k) in rb[v] for v in VARIANTS},
            "in_panav_flags_only": (e, k) in rb["panav_v2_flags_only"],
            "rbmrb_sequence": rseq,
            "rbmrb_length": L,
        }
        _add_rbmrb_fields(row, rbrec)
        s = snap[e]
        status = _add_snapshot_fields(row, s, k, rseq)

        # TriZOD candidates
        raw = rb_raw(rbrec)
        row["rb_raw_source"] = raw.get("_source")
        cand = None
        if status == "ok":
            if e not in ds_entries:
                status = "entry_not_in_trizod"
            else:
                cand = ds_by_list.get((e, row["st_id"]))
                if cand is None:
                    status = "list_not_in_trizod"
        _add_snapshot_content(row, s, raw, rseq, k)
        cm_all = _add_trizod_content(row, e, raw, rseq, ds_rel_by_entry, tseq_of, tz)

        chosen = None
        if cand is not None:
            row["n_trizod_candidates"] = len(cand)
            row["trizod_candidate_ids"] = ";".join(sorted(cand["id"]))
            fe = row["snapshot_first_entity_id"]

            def rank(cid):
                c = cm_all.get(cid) or {"n_exact": 0}  # noqa: B023  sorted() below, this iteration
                rr = ds_idx.loc[cid]
                return (
                    rr["entity_id"] == fe,  # noqa: B023  sorted() below, this iteration
                    c["n_exact"],
                    tseq_of[cid] == rseq,  # noqa: B023  sorted() below, this iteration
                    -1 if pd.isna(rr["total_bbshifts"]) else int(rr["total_bbshifts"]),
                )

            # stable sort: smallest id first among equal ranks (rule 3e)
            ordered = sorted(sorted(cand["id"]), key=rank, reverse=True)
            chosen = ordered[0]
            mp = map_positions(rseq, tseq_of[chosen])
            if mp["relation"] == "sequence_mismatch":
                status = "sequence_mismatch"
            else:
                status = "matched"
        else:
            row["n_trizod_candidates"] = 0
            row["trizod_candidate_ids"] = None
        row["match_status"] = status
        status_counter[status] += 1

        # chosen chain fields
        row["trizod_id"] = chosen
        if chosen is not None:
            rr = ds_idx.loc[chosen]
            tseq = tseq_of[chosen]
            mp = map_positions(rseq, tseq)
            _add_chosen_chain_fields(row, rr, tseq, mp, cm_all.get(chosen, {}), L)

            # ---------------- residues
            same_seq = [c for c in cand["id"] if tseq_of[c] == tseq]
            row["n_candidates_same_seq"] = len(same_seq)
            res_parts.append(
                residue_block(
                    e, k, rseq, rbrec, chosen, tseq, mp["map"], rr, same_seq, tz
                )
            )
        else:
            res_parts.append(
                residue_block(e, k, rseq, rbrec, None, None, None, None, [], tz)
            )
        list_rows.append(row)

    log(f"[3] lists by match_status: {dict(status_counter)}")
    SUMMARY["match_status"] = dict(status_counter)

    lists = pd.DataFrame(list_rows)
    lists["content_flag"] = [content_flag(r) for r in lists.itertuples(index=False)]
    _to_nullable_bool(lists)
    lists.to_parquet(OUT / "lists.parquet", index=False)
    log(
        f"[5a] wrote {OUT / 'lists.parquet'}: {len(lists):,} rows x {lists.shape[1]} cols"
    )

    res = pd.concat(res_parts, ignore_index=True)
    res.to_parquet(OUT / "residues.parquet", index=False)
    log(
        f"[5b] wrote {OUT / 'residues.parquet'}: {len(res):,} rows x {res.shape[1]} cols"
    )

    summarize(lists, res)
    (OUT / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=_jd))
    log(f"wrote {OUT / 'summary.json'}")
    return 0


def content_flag(r) -> str:
    """One label per list for how well the deposited values reproduce rBMRB's raw ones.

    rbmrb_empty: rBMRB carries no H/N/CA/CB/C value; no_snapshot: entry not in the
    2026-11-11 snapshot; snapshot_differs: the snapshot's own k-th list reproduces
    < 99 % of rBMRB's raw values (entry revised since the rBMRB dump); unmatched: no
    TriZOD chain; exact: TriZOD list mean reproduces 100 %; assembly_pooling: snapshot
    100 % (>= 99 %) but TriZOD < 100 %, i.e. rBMRB averaged rows TriZOD keeps apart
    (other assemblies / states not in the TriZOD list); trizod_differs: anything else.
    """
    n_rb = sum(
        getattr(r, f"n_rb_{m}_{a}")
        for m in ("noref", "lacs", "panav")
        for a in CONTENT_ATOMS
    )
    if n_rb == 0:
        return "rbmrb_empty"
    if r.snapshot_status != "ok":
        return "no_snapshot"
    if not (r.snap_k_frac_exact >= 0.99):
        return "snapshot_differs"
    if r.match_status != "matched":
        return "unmatched"
    if r.content_list_frac_exact == 1:
        return "exact"
    if r.content_list_frac_exact < 1:
        return "assembly_pooling"
    return "trizod_differs"


def _jd(o):
    """JSON fallback for summary.json: NumPy scalars as Python ones, the rest as str."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def residue_block(e, k, rseq, rbrec, cid, tseq, m, rr, same_seq, tz) -> pd.DataFrame:
    """The residues.parquet rows of one list: one per (rBMRB residue, atom) with any
    rBMRB value, mask or PANAV flag, or a value of the chosen chain ``cid``.

    ``m`` maps rBMRB index -> TriZOD index (-1 unmapped), ``rr`` is the chain's
    trizod_dataset row and ``same_seq`` its list's chains with the same sequence (the
    ``tz_val_ppm_listmean`` mean). With ``cid`` None only the rBMRB columns are filled.
    """
    L = len(rseq)
    parts = []
    idx = np.arange(L)
    if cid is not None:
        mapped = m >= 0
        tzi = np.where(mapped, m, 0)
        g = np.asarray(rr["gscores"], dtype=float)
        z = np.asarray(rr["zscores"], dtype=float)
        kk = np.asarray(rr["k"], dtype=float)
        msk = np.asarray(rr["mask"], dtype=bool)
        gcol = np.where(mapped, g[tzi], np.nan)
        zcol = np.where(mapped, z[tzi], np.nan)
        kcol = np.where(mapped, kk[tzi], np.nan)
        mcol = pd.array(np.where(mapped, msk[tzi], False), dtype="boolean")
        mcol[~mapped] = pd.NA
        tz_res = np.array(list(tseq))[tzi]
        tz_res = np.where(mapped, tz_res, None)
        tz_seqid = pd.array(np.where(mapped, m + 1, 0), dtype="Int32")
        tz_seqid[~mapped] = pd.NA
    for a in ATOMS:
        d = {}
        for mth in ("noref", "lacs", "panav"):
            r = rbrec[mth]
            if r is not None and a in r:
                d[f"rb_{mth}"] = r[a]
                d[f"rb_{mth}_mask"] = r[f"{a}_mask"]
            else:
                d[f"rb_{mth}"] = np.full(L, np.nan)
                d[f"rb_{mth}_mask"] = np.zeros(L, dtype=bool)
        r = rbrec["panav"]
        d["rb_panav_flag"] = (
            r[f"{a}_flag"] if r is not None else np.zeros(L, dtype=bool)
        )
        if cid is not None:

            def take(field):
                arr = tz.dense(cid, a, field)  # noqa: B023  called below, this iteration
                out = arr[tzi]
                if out.dtype == object:
                    out = np.where(mapped, out, None)
                else:
                    out = np.where(mapped, out, np.nan)
                return out

            d["tz_comp_id"] = take("comp")
            d["tz_val_ppm"] = take("val_ppm")
            d["tz_val_corrected_ppm"] = take("val_corrected_ppm")
            d["tz_offset_applied_ppm"] = take("offset_applied_ppm")
            d["tz_offset_source"] = take("src")
            d["tz_val_err_ppm"] = take("val_err_ppm")
            d["tz_amb_max"] = take("amb_max")
            d["tz_n_rows"] = take("n_rows")
            d["tz_mad_z"] = take("mad_z")
            d["tz_far_outlier_any"] = take("far")
            if len(same_seq) > 1:
                stack = np.vstack([tz.dense(c, a)[tzi] for c in same_seq])
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    lm = np.where(
                        np.isfinite(stack).any(0),
                        np.nanmean(np.where(np.isfinite(stack), stack, np.nan), axis=0),
                        np.nan,
                    )
                d["tz_val_ppm_listmean"] = np.where(mapped, lm, np.nan)
                d["tz_n_chains_listmean"] = np.where(
                    mapped, np.isfinite(stack).sum(0), 0
                ).astype(float)
            else:
                d["tz_val_ppm_listmean"] = d["tz_val_ppm"]
                d["tz_n_chains_listmean"] = np.isfinite(d["tz_val_ppm"]).astype(float)
        keep = (
            ~np.isnan(d["rb_noref"])
            | ~np.isnan(d["rb_lacs"])
            | ~np.isnan(d["rb_panav"])
            | d["rb_noref_mask"]
            | d["rb_lacs_mask"]
            | d["rb_panav_mask"]
            | d["rb_panav_flag"]
        )
        if cid is not None:
            keep |= ~np.isnan(d["tz_val_ppm"])
        if not keep.any():
            continue
        blk = {
            "key": f"{e}_{k}",
            "entry_id": e,
            "k": np.full(keep.sum(), k, dtype=np.int32),
            "rb_idx": (idx[keep] + 1).astype(np.int32),
            "rb_res": np.array(list(rseq))[keep],
            "atom": a,
        }
        for c, v in d.items():
            blk[c] = v[keep]
        if cid is not None:
            blk["trizod_id"] = cid
            blk["tz_seq_id"] = tz_seqid[keep]
            blk["tz_res"] = tz_res[keep]
            blk["tz_gscore"] = gcol[keep]
            blk["tz_zscore"] = zcol[keep]
            blk["tz_k"] = kcol[keep]
            blk["tz_scored"] = mcol[keep]
        parts.append(pd.DataFrame(blk))
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _vc(s: pd.Series) -> dict:
    """value_counts as a JSON-safe {str: int} dict (null -> 'null')."""
    return {("null" if pd.isna(k) else str(k)): int(v) for k, v in s.items()}


def _frac_exact_bins(s: pd.Series) -> dict:
    """Counts of a share of exactly reproduced values: = 1, >= 0.99, >= 0.9, < 0.5, NaN."""
    return {
        "eq1": int((s == 1).sum()),
        "ge0.99": int((s >= 0.99).sum()),
        "ge0.9": int((s >= 0.9).sum()),
        "lt0.5": int((s < 0.5).sum()),
        "nan": int(s.isna().sum()),
    }


def summarize(lists: pd.DataFrame, res: pd.DataFrame) -> None:
    """Fill SUMMARY with the match, sequence, content and per-atom pair counts of
    ``lists`` and ``res`` (lists.parquet, residues.parquet) and log every entry."""
    S = SUMMARY
    mt = lists[lists["match_status"] == "matched"]
    S["lists_total"] = len(lists)
    S["lists_matched"] = len(mt)
    S["matched_chains_distinct"] = int(mt["trizod_id"].nunique())
    S["matched_by_variant"] = {v: int(mt[f"in_{v}"].sum()) for v in VARIANTS}
    S["lists_by_variant_status"] = {
        v: lists.loc[lists[f"in_{v}"]].match_status.value_counts().to_dict()
        for v in VARIANTS
    }
    S["multi_candidate_lists"] = int((mt["n_trizod_candidates"] > 1).sum())
    S["multi_candidate_lists_diff_seq"] = int(
        (mt["n_trizod_candidates"] > mt["n_candidates_same_seq"]).sum()
    )
    S["seq_relation"] = mt["seq_relation"].value_counts().to_dict()
    S["seq_substring_ambiguous"] = int(
        mt["seq_substring_ambiguous"].fillna(False).sum()
    )
    S["snapshot_seq_equal"] = (
        lists["snapshot_seq_equal"].value_counts(dropna=False).pipe(_vc)
    )
    S["order_content_agree"] = (
        lists["order_content_agree"].value_counts(dropna=False).pipe(_vc)
    )
    S["snap_order_ok"] = lists["snap_order_ok"].value_counts(dropna=False).pipe(_vc)
    S["snap_order_ok_by_status"] = {
        st: g["snap_order_ok"].value_counts(dropna=False).pipe(_vc)
        for st, g in lists.groupby("match_status")
    }
    S["snap_best_k_ne_k"] = int(
        (
            lists["snap_best_k"].notna()
            & (lists["snap_best_k"] != lists["k"])
            & (lists["snap_order_ok"] == False)  # noqa: E712  elementwise on a nullable column
        ).sum()
    )
    S["snap_k_frac_exact"] = _frac_exact_bins(lists["snap_k_frac_exact"])
    S["content_list_frac_exact_matched"] = _frac_exact_bins(
        mt["content_list_frac_exact"]
    )
    S["rbmrb_empty_lists"] = int(
        (
            lists[
                [f"n_rb_{m}_{a}" for m in ("noref", "lacs", "panav") for a in ATOMS]
            ].sum(axis=1)
            == 0
        ).sum()
    )
    S["content_flag"] = lists["content_flag"].value_counts(dropna=False).pipe(_vc)
    fe = mt["content_frac_exact"]
    S["content_frac_exact_matched"] = {
        **_frac_exact_bins(fe),
        "median": float(fe.median()),
    }
    S["matched_split"] = mt["tz_split"].value_counts(dropna=False).pipe(_vc)
    S["matched_train_tier"] = mt["tz_train_tier"].value_counts(dropna=False).pipe(_vc)
    S["matched_pool_tier"] = mt["tz_pool_tier"].value_counts(dropna=False).pipe(_vc)
    # residues
    S["residue_rows"] = len(res)
    S["residue_rows_matched_lists"] = int(res["trizod_id"].notna().sum())
    pairs = {}
    for a in ATOMS:
        r = res[(res["atom"] == a) & res["trizod_id"].notna()]
        tzv = r["tz_val_ppm"].notna()
        pairs[a] = {
            "noref_vs_tz_raw": int((r["rb_noref"].notna() & tzv).sum()),
            "lacs_vs_tz_raw": int((r["rb_lacs"].notna() & tzv).sum()),
            "panav_vs_tz_raw": int((r["rb_panav"].notna() & tzv).sum()),
            "noref_vs_tz_corrected": int(
                (r["rb_noref"].notna() & r["tz_val_corrected_ppm"].notna()).sum()
            ),
            "lacs_vs_tz_corrected": int(
                (r["rb_lacs"].notna() & r["tz_val_corrected_ppm"].notna()).sum()
            ),
            "panav_vs_tz_corrected": int(
                (r["rb_panav"].notna() & r["tz_val_corrected_ppm"].notna()).sum()
            ),
            "noref_with_gscore": int(
                (r["rb_noref"].notna() & r["tz_gscore"].notna()).sum()
            ),
            "tz_only": int(
                (
                    tzv
                    & r["rb_noref"].isna()
                    & r["rb_lacs"].isna()
                    & r["rb_panav"].isna()
                ).sum()
            ),
            "rb_noref_unmapped": int(
                (r["rb_noref"].notna() & r["tz_seq_id"].isna()).sum()
            ),
            "noref_exact_raw": int(
                ((r["rb_noref"] - r["tz_val_ppm"]).abs() < EXACT_TOL).sum()
            ),
            "noref_exact_raw_listmean": int(
                ((r["rb_noref"] - r["tz_val_ppm_listmean"]).abs() < EXACT_TOL).sum()
            ),
            "panav_flagged": int(r["rb_panav_flag"].sum()),
        }
    S["per_atom_pairs_matched"] = pairs
    # sign-convention check: lacs - noref vs offset (rBMRB convention)
    sign = {}
    lm = lists.set_index("key")
    for a in RB_OFF_ATOMS:
        r = res[(res["atom"] == a) & res["rb_lacs"].notna() & res["rb_noref"].notna()]
        off = r["key"].map(lm[f"rbmrb_lacs_add_{a}_ppm"])
        dlt = (r["rb_lacs"] - r["rb_noref"]) - off
        sign[a] = {
            "n": int(len(r)),
            "max_abs_lacs_minus_noref_minus_add": float(dlt.abs().max())
            if len(r)
            else None,
        }
    S["rbmrb_sign_check_lacs"] = sign
    for k_, v in S.items():
        if k_ == "keys_not_in_noref_list":
            continue
        log(f"  {k_}: {v}")


if __name__ == "__main__":
    sys.exit(main())
