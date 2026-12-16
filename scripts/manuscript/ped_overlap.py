#!/usr/bin/env python3
"""Overlap of the TriZOD release with the Protein Ensemble Database (PED).

A chain overlaps a PED entry when the entry lies on the chain's first UniProt accession
and at least ten of the chain's scored residues fall in one of the entry's UniProt ranges:
the fragments of its detail record, else "(region a - b)" in its title, else the whole
protein. A chain counts once per entry, however many of its ranges it overlaps. Benchmark-grade chains are unbound, with ``label_tier_source`` moderate or strict.

Inputs:
  --ped-dir   the dated PED download, checked against its MANIFEST.json (default
              data/external/ped/2026-12-07 under $TRIZOD_DATA_ROOT or the repository):
              pages/p*.json, the /v1/entries search pages; slim/PED*.json, the detail
              records of detail_ids.txt cut to the fields read here. The full records
              were not kept, so slim/ is the stored input.
  --parquet   trizod_dataset.parquet (default: data/release/trizod-dataset-v<version>
              of the code's dataset version, under the same data root)
Outputs: in --out-dir per_method.csv, nmr_order_of_covered_residues.csv,
  experimental_entries.csv, ped_trizod_pairs.csv, ped_ranges_matched.csv and
  overlap_summary.md; with --numbers, the macros of the manuscript (numbers_ped.tex).

Run (a worktree sets TRIZOD_DATA_ROOT=<checkout holding data/>):
    uv run --with pyarrow --with tabulate python scripts/manuscript/ped_overlap.py \\
        --out-dir <dir> --numbers <draft>/numbers/numbers_ped.tex
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from texmacros import I, Macros

from trizod import paths
from trizod.bmrb.xref_sources import verify_manifest
from trizod.dataset import release_info as ri
from trizod.dataset.class_balance import TEST_SPLITS

PED_DIR = Path("data/external/ped/2026-12-07")
#: Scored TriZOD residues inside a PED range to count a chain as overlapping.
MIN_RES = 10
GOOD_TIERS = {"moderate", "strict"}

METHODS = [  # first match wins; searched in the entry title
    (r"^AFX-IDPCG", "AlphaFlex (AFX-IDPCG)"),
    (r"^AFX-IDPForge", "AlphaFlex (AFX-IDPForge)"),
    (r"^AF-CALVADOS", "AF-CALVADOS"),
    (r"^HyRes", "HyRes"),
    (r"^bAIes", "bAIes"),
    (r"^IDPForge", "IDPForge"),
    (r"^AFFLECTO", "AFflecto"),
    (r"^COCOEMU", "CocoEmu"),
    (r"^STARLING", "STARLING"),
    (r"idpGAN", "idpGAN"),
    (r"^allatom-multi", "allatom-multi"),
]
ORDER = [  # rows of per_method.csv, before "ALL predicted" and "ALL"
    "experimental",
    "AlphaFlex (AFX-IDPCG)",
    "AlphaFlex (AFX-IDPForge)",
    "AF-CALVADOS",
    "HyRes",
    "bAIes",
    "IDPForge",
    "AFflecto",
    "CocoEmu",
    "STARLING",
    "idpGAN",
    "other predicted",
    "allatom-multi",
]
REGION = re.compile(r"\(region (\d+)\s*-\s*(\d+)\)")
NMR_WORDS = (
    "nmr",
    "noe",
    "hsqc",
    "pre",
    "rdc",
    "relaxation",
    "j-coupling",
    "nuclear magnetic resonance",
)
CAVEATS = """## Caveats

- Matching is on exact UniProt accession plus residue range. PED entries that use isoform accessions
  (e.g. tau 2N4R, P10636-8; ~640 entries) do not match TriZOD's canonical accessions, so famous IDPs are undercounted.
- Ranges: exact fragment ranges for all experimental entries (PED detail records); "(region a - b)" from the title for
  the DisProt-region predictions; whole protein assumed for the remaining predictions (checked on a random sample of
  20 predicted entries' detail records: all start at residue 1 and span the whole protein).
- "Benchmark-grade" is defined here, not in the TriZOD paper: unbound and labels from the moderate or strict tier.
- The NMR-order table pools chains per UniProt residue (mean G) and ignores pH/temperature differences.
- Chemical-shift use is read from PED ontology terms and PEDCV term names; NMR entries without an explicit
  chemical-shift term may still have used shifts.
"""


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def check_download(ped_dir: Path) -> dict:
    """The download's MANIFEST.json, after checking that it lists exactly the files read
    here and that each has the SHA-256 the manifest records."""
    read = ["detail_ids.txt"] + [
        p.relative_to(ped_dir).as_posix()
        for p in sorted(ped_dir.glob("pages/p*.json"))
        + sorted(ped_dir.glob("slim/*.json"))
    ]
    try:
        manifest = verify_manifest(ped_dir, read)
    except (OSError, ValueError) as err:
        raise SystemExit(f"{ped_dir}: {err}") from err
    if missing := sorted(set(manifest["files"]) - set(read)):
        raise SystemExit(f"{ped_dir}: files of MANIFEST.json not found: {missing[:5]}")
    return manifest


# ---------------------------------------------------------------------------- PED
def method_of(desc):
    if desc.get("ensembles_type") == "experimental":
        return "experimental"
    t = desc["title"]
    for rx, lab in METHODS:
        if re.search(rx, t, re.IGNORECASE):
            return lab
    return "other predicted"


def term_names(obj):
    """All 'name' values in a nested PEDCV structure (term names only, never definitions)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "name" and isinstance(v, str):
                yield v
            else:
                yield from term_names(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from term_names(v)


def ranges_from_detail(rec):
    out = []
    for ch in rec.get("construct_chains") or []:
        for fr in ch.get("fragments") or []:
            acc = fr.get("uniprot_acc")
            if acc and fr.get("start_position") and fr.get("end_position"):
                out.append(
                    (acc, int(fr["start_position"]), int(fr["end_position"]), "detail")
                )
    return out


def ranges_from_search(rec):
    accs = []
    for ch in rec.get("construct_chains") or []:
        for fr in ch.get("fragments") or []:
            if fr.get("uniprot_acc") and fr["uniprot_acc"] not in accs:
                accs.append(fr["uniprot_acc"])
    m = REGION.search(rec["description"]["title"])
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        return [(acc, a, b, "title") for acc in accs]
    return [(acc, 1, math.inf, "whole protein (assumed)") for acc in accs]


def load_ped(ped_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per PED entry (``ped``, indexed by entry_id) and its UniProt ranges (``pr``)."""
    entries, ranges = [], []
    for f in sorted((ped_dir / "pages").glob("p*.json")):
        for rec in read_json(f)["result"]:
            d = rec["description"]
            eid = rec["entry_id"]
            terms = {t["name"].lower() for t in d.get("ontology_terms") or []}
            bmrb = [
                x["id"]
                for x in d.get("experimental_cross_reference") or []
                if x.get("db", "").lower() == "bmrb"
            ]
            disprot = [
                x["id"]
                for x in d.get("entry_cross_reference") or []
                if x.get("db", "").lower() == "disprot"
            ]
            entries.append(
                {
                    "entry_id": eid,
                    "method": method_of(d),
                    "ensembles_type": d.get("ensembles_type"),
                    "title": d["title"],
                    "bmrb_xrefs": ";".join(bmrb),
                    "disprot_xrefs": ";".join(disprot),
                    "uses_chemical_shifts": any("chemical shift" in t for t in terms),
                    "measurement_terms": ";".join(sorted(terms)),
                    "pedcv_terms": "",  # set from the detail record, if any
                    "has_detail": None,
                }
            )
            det = ped_dir / "slim" / f"{eid}.json"
            detail = None
            if det.exists():
                try:
                    detail = read_json(det)
                except json.JSONDecodeError:
                    detail = None
            if detail is not None:
                cv_names = {n.lower() for n in term_names(detail.get("ped_cv"))}
                entries[-1]["uses_chemical_shifts"] |= any(
                    "chemical shift" in n for n in cv_names
                )
                entries[-1]["pedcv_terms"] = ";".join(sorted(cv_names))
                entries[-1]["has_detail"] = True
            rr = ranges_from_detail(detail) if detail is not None else []
            if not rr:
                rr = ranges_from_search(rec)
            for acc, a, b, src in rr:
                ranges.append(
                    {
                        "entry_id": eid,
                        "acc": acc,
                        "start": a,
                        "end": b,
                        "range_source": src,
                    }
                )
    ped = pd.DataFrame(entries).drop_duplicates("entry_id").set_index("entry_id")
    pr = pd.DataFrame(ranges).drop_duplicates()
    return ped, pr


def detail_counts(ped_dir: Path, ped: pd.DataFrame) -> dict:
    """Experimental and predicted entries with a detail record (slim/), after checking
    that these are exactly the entries of detail_ids.txt."""
    listed = set((ped_dir / "detail_ids.txt").read_text().split())
    read = set(ped.index[ped.has_detail.notna()])
    if listed != read:
        raise SystemExit(
            f"detail records read ({len(read)}) are not the {len(listed)} entries of "
            f"detail_ids.txt: {sorted(listed ^ read)[:5]}"
        )
    return ped.loc[sorted(read), "ensembles_type"].value_counts().to_dict()


# ---------------------------------------------------------------------------- TriZOD
def load_trizod(parquet: Path):
    """The release's chains (``tz``) and their scored residues with a UniProt position
    (``res``: chain, acc, pos, g, good), on each chain's first UniProt accession."""
    cols = [
        "id",
        "entry_id",
        "uniprot_ids",
        "uniprot_positions",
        "gscores",
        "mask",
        "split",
        "label_tier_source",
        "is_bound",
        "n_scored",
        "ph",
        "temperature",
    ]
    tz = pd.read_parquet(parquet, columns=cols)
    tz["acc"] = tz.uniprot_ids.map(lambda x: x[0] if x is not None and len(x) else None)
    tz["good"] = (~tz.is_bound.fillna(True)) & tz.label_tier_source.isin(GOOD_TIERS)
    rows = []
    for r in tz.itertuples(index=False):
        if r.acc is None or r.uniprot_positions is None:
            continue
        pos = (
            pd.to_numeric(pd.Series(list(r.uniprot_positions)), errors="coerce")
            .fillna(-1)
            .to_numpy(np.int64)
        )
        keep = np.asarray(r.mask, dtype=bool) & (pos > 0)
        if keep.any():
            rows.append(
                pd.DataFrame(
                    {
                        "chain": r.id,
                        "acc": r.acc,
                        "pos": pos[keep],
                        "g": np.asarray(r.gscores, dtype=float)[keep],
                        "good": r.good,
                    }
                )
            )
    res = pd.concat(rows, ignore_index=True)
    return tz, res


# ---------------------------------------------------------------------------- matching
def _in_range(g: pd.DataFrame, start, end) -> pd.DataFrame:
    """The rows of ``g`` (sorted by ``pos``) with ``start <= pos <= end``."""
    p = g.pos.to_numpy()
    return g.iloc[np.searchsorted(p, start, "left") : np.searchsorted(p, end, "right")]


def match_ranges(pr, ped, tz, res):
    """Per PED range, the TriZOD chains with >= MIN_RES scored residues inside it (``m``),
    and one row per range and chain (``pairs``; an entry with several ranges on the
    chain's accession can hold a chain more than once)."""
    all_tz_accs = defaultdict(set)  # acc -> chain ids (any of uniprot_ids)
    for cid, ids in zip(tz.id, tz.uniprot_ids):
        for a in ids if ids is not None else []:
            all_tz_accs[a].add(cid)
    # per accession, sorted by position (stable: a position keeps its rows' order)
    res_by_acc = {a: g.sort_values("pos", kind="stable") for a, g in res.groupby("acc")}
    chain_meta = tz.set_index("id")[
        [
            "entry_id",
            "split",
            "label_tier_source",
            "is_bound",
            "good",
            "ph",
            "temperature",
        ]
    ].rename(columns={"entry_id": "bmrb_entry_id"})  # entry_id: the PED entry
    match_rows, pair_rows = [], []
    for r in pr.itertuples(index=False):
        g = res_by_acc.get(r.acc)
        base = {
            "entry_id": r.entry_id,
            "acc": r.acc,
            "start": r.start,
            "end": r.end,
            "range_source": r.range_source,
            "protein_in_trizod": r.acc in all_tz_accs,
        }
        if g is None:
            match_rows.append(
                base
                | {
                    "n_chains": 0,
                    "n_chains_good": 0,
                    "uniq_res": 0,
                    "uniq_res_good": 0,
                    "uniq_res_disordered": 0,
                }
            )
            continue
        sub = _in_range(g, r.start, r.end)
        per_chain = sub.groupby("chain").size()
        ok = per_chain[per_chain >= MIN_RES].index
        sub_ok = sub[sub.chain.isin(ok)]
        sub_good = sub_ok[sub_ok.good]
        mean_g = sub_ok.groupby("pos").g.mean()
        match_rows.append(
            base
            | {
                "n_chains": len(ok),
                "n_chains_good": sub_good.chain.nunique(),
                "uniq_res": sub_ok.pos.nunique(),
                "uniq_res_good": sub_good.pos.nunique(),
                "uniq_res_disordered": int((mean_g >= ri.DISORDER_CUT).sum()),
            }
        )
        for c in ok:
            pair_rows.append(
                {
                    "entry_id": r.entry_id,
                    "chain": c,
                    "acc": r.acc,
                    "n_res_in_range": int(per_chain[c]),
                }
            )
    m = pd.DataFrame(match_rows).merge(
        ped[["method"]], left_on="entry_id", right_index=True
    )
    pairs = pd.DataFrame(pair_rows).merge(
        ped[["method"]], left_on="entry_id", right_index=True
    )
    pairs = pairs.merge(chain_meta, left_on="chain", right_index=True)
    return m, pairs, res_by_acc


def summarise(m, pairs, ped, method_mask_m, method_mask_p, label):
    mm, pp = m[method_mask_m], pairs[method_mask_p]
    e_total = {
        "ALL": len(ped),
        "ALL predicted": int((ped.method != "experimental").sum()),
    }.get(label, int((ped.method == label).sum()))
    e_prot = mm[mm.protein_in_trizod].entry_id.nunique()
    e_res = mm[mm.n_chains > 0].entry_id.nunique()
    e_good = mm[mm.n_chains_good > 0].entry_id.nunique()
    return {
        "method": label,
        "ped_entries": e_total,
        "entries_protein_in_trizod": e_prot,
        "entries_residue_overlap": e_res,
        "entries_benchmark_grade": e_good,
        "uniprot_accs_overlap": mm[mm.n_chains > 0].acc.nunique(),
        "trizod_chains_overlap": pp.chain.nunique(),
        "trizod_chains_benchmark_grade": pp[pp.good].chain.nunique(),
        "trizod_test_chains": pp[pp.split.isin(TEST_SPLITS)].chain.nunique(),
        "entry_chain_pairs": len(pp[["entry_id", "chain"]].drop_duplicates()),
    }


def per_method(m, pairs, ped) -> pd.DataFrame:
    summ = [
        summarise(m, pairs, ped, m.method == k, pairs.method == k, k)
        for k in ORDER
        if (ped.method == k).any()
    ]
    pred_m, pred_p = m.method != "experimental", pairs.method != "experimental"
    summ.append(summarise(m, pairs, ped, pred_m, pred_p, "ALL predicted"))
    summ.append(summarise(m, pairs, ped, m.method.notna(), pairs.method.notna(), "ALL"))
    return pd.DataFrame(summ)


# ---------------------------------------------------------------------------- coverage
def coverage(pr, ped, res, res_by_acc):
    """The (acc, pos) keys of TriZOD's scored residues inside any PED range, and the NMR
    order (mean G over benchmark-grade chains per UniProt residue) of those each PED
    source covers."""
    covered = set()
    covered_by_method = defaultdict(set)
    pr_m = pr.merge(ped[["method"]], left_on="entry_id", right_index=True)
    for r in pr_m.itertuples(index=False):
        g = res_by_acc.get(r.acc)
        if g is None:
            continue
        sub = _in_range(g, r.start, r.end)
        keys = set(zip(sub.acc, sub.pos))
        covered |= keys
        covered_by_method[r.method] |= keys
    g_good_d = res[res.good].groupby(["acc", "pos"]).g.mean().to_dict()
    order_rows = []
    for k in [*ORDER, "ALL predicted"]:
        keys = (
            set().union(
                *[v for mk, v in covered_by_method.items() if mk != "experimental"]
            )
            if k == "ALL predicted"
            else covered_by_method.get(k, set())
        )
        gs = np.array([g_good_d[x] for x in keys if x in g_good_d])
        if not len(gs):
            continue
        order_rows.append(
            {
                "method": k,
                "residues_benchmark_grade": len(gs),
                "ordered_pct": round(100 * (gs < ri.ORDERED_CUT).mean(), 1),
                "intermediate_pct": round(
                    100 * ((gs >= ri.ORDERED_CUT) & (gs < ri.DISORDER_CUT)).mean(), 1
                ),
                "disordered_pct": round(100 * (gs >= ri.DISORDER_CUT).mean(), 1),
            }
        )
    return covered, pd.DataFrame(order_rows)


def experimental_entries(ped, m, pairs, tz) -> pd.DataFrame:
    """The experimental PED entries: BMRB links into TriZOD, overlap (``n_chains``,
    ``n_chains_good``: distinct chains per entry), and evidence."""
    tz_entries = set(tz.entry_id)
    exp = ped[ped.method == "experimental"].copy()
    exp["bmrb_in_trizod"] = exp.bmrb_xrefs.map(
        lambda s: ";".join(b for b in s.split(";") if b and b in tz_entries)
    )
    exp_m = (
        m[m.method == "experimental"]
        .groupby("entry_id")
        .agg(
            accs=("acc", lambda s: ";".join(sorted(set(s)))),
            protein_in_trizod=("protein_in_trizod", "any"),
            uniq_res=("uniq_res", "sum"),
            range_source=("range_source", lambda s: ";".join(sorted(set(s)))),
        )
    )
    ep = pairs[pairs.method == "experimental"]
    for col, sel in (("n_chains", ep), ("n_chains_good", ep[ep.good])):
        n = sel.groupby("entry_id").chain.nunique()
        exp_m[col] = n.reindex(exp_m.index, fill_value=0)
    exp_m = exp_m[["accs", "protein_in_trizod", "n_chains", "n_chains_good", "uniq_res",
                   "range_source"]]  # fmt: skip
    exp = exp.join(exp_m)
    all_terms = (
        exp.measurement_terms.fillna("") + ";" + exp.pedcv_terms.fillna("")
    ).str.lower()
    exp["evidence"] = np.where(
        exp.uses_chemical_shifts,
        "chemical shifts used",
        np.where(
            all_terms.map(lambda t: any(w in t for w in NMR_WORDS)),
            "NMR, no chemical-shift term",
            "no NMR (SAXS/FRET/EPR/MD)",
        ),
    )
    return exp


# ---------------------------------------------------------------------------- report
def report(version, ped, pr, tz, res, summ, covered, order_df, exp) -> str:
    """overlap_summary.md; adds the column ``bmrb_link_into_trizod`` to ``exp``."""
    tz_uniq = set(zip(res.acc, res.pos))
    tz_uniq_good = set(zip(res[res.good].acc, res[res.good].pos))
    lines = []
    P = lines.append
    P(f"# TriZOD v{version} x PED overlap\n")
    P(
        f"PED entries downloaded: {len(ped):,} ({(ped.ensembles_type == 'experimental').sum():,} experimental, "
        f"{(ped.ensembles_type == 'predicted').sum():,} predicted). TriZOD chains: {len(tz):,}, "
        f"{tz.acc.notna().sum():,} with UniProt; {len(tz_uniq):,} distinct scored UniProt residues "
        f"({len(tz_uniq_good):,} in benchmark-grade chains).\n"
    )
    P(
        f"A TriZOD chain overlaps a PED entry when >= {MIN_RES} of its scored residues fall inside the entry's UniProt range. "
        f"Benchmark-grade = unbound and labels from the moderate or strict tier.\n"
    )
    P(
        "Range sources: "
        + ", ".join(f"{k} {v:,}" for k, v in pr.range_source.value_counts().items())
        + "\n"
    )
    P(summ.to_markdown(index=False))
    P("")
    P(
        f"Distinct TriZOD scored UniProt residues inside any PED range: {len(covered & tz_uniq):,} of {len(tz_uniq):,} "
        f"({len(covered & tz_uniq) / len(tz_uniq):.1%}); benchmark-grade: {len(covered & tz_uniq_good):,} of {len(tz_uniq_good):,}.\n"
    )
    P(
        "NMR order (TriZOD G, benchmark-grade chains) of the residues each PED source covers:\n"
    )
    P(order_df.to_markdown(index=False))
    P("")
    n_bmrb = (exp.bmrb_in_trizod.str.len() > 0).sum()
    P(
        f"Experimental PED entries: {len(exp)}; with a BMRB cross-reference: {(exp.bmrb_xrefs.str.len() > 0).sum()}; "
        f"whose BMRB entry is in TriZOD: {n_bmrb}; tagged 'chemical shift': {exp.uses_chemical_shifts.sum()}."
    )
    exp["bmrb_link_into_trizod"] = exp.bmrb_in_trizod.fillna("") != ""
    ev = (
        exp[exp.n_chains > 0]
        .groupby(["evidence", "bmrb_link_into_trizod"])
        .agg(
            entries=("title", "size"),
            trizod_chains=("n_chains", "sum"),
            benchmark_grade_chains=("n_chains_good", "sum"),
        )
        .reset_index()
    )
    P(
        "\nExperimental PED entries that overlap TriZOD residues, by how the ensemble was built "
        "(chain counts are entry-chain pairs):\n"
    )
    P(ev.to_markdown(index=False))
    indep = exp[(exp.n_chains > 0) & (exp.evidence == "no NMR (SAXS/FRET/EPR/MD)")]
    P(
        f"\nIndependent of NMR altogether (no NMR terms): {len(indep)} entries, "
        f"{indep.accs.nunique()} distinct protein sets.\n"
    )
    P(CAVEATS)
    return "\n".join(lines)


# ---------------------------------------------------------------------------- numbers
def numbers(summ, details, retrieved: str) -> Macros:
    """The macros of numbers_ped.tex."""
    M = Macros()
    pred = summ.set_index("method").loc["ALL predicted"]
    M.add(
        "nPedPredOverlapChains",
        I(pred.trizod_chains_benchmark_grade),
        f"unbound moderate- or strict-tier chains (label_tier_source) with at least {MIN_RES} "
        "scored residues inside a range of a predicted PED ensemble "
        "| src: ped_overlap.per_method, row 'ALL predicted', trizod_chains_benchmark_grade",
    )
    src = "src: ped_overlap.detail_counts (slim/ = detail_ids.txt)"
    M.add(
        "nPedEntriesExperimental",
        I(details.get("experimental", 0)),
        f"experimental PED entries whose detail record was downloaded | {src}",
    )
    M.add(
        "nPedEntriesPredicted",
        I(details.get("predicted", 0)),
        f"predicted PED entries whose detail record was downloaded | {src}",
    )
    d = date.fromisoformat(retrieved)
    M.add(
        "datePedRetrieved",
        f"{d.day} {d:%B %Y}",
        "date the PED entries were downloaded | src: MANIFEST.json of the PED download",
    )
    return M


def main(argv=None) -> None:
    root = paths.data_root()
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--ped-dir", type=Path, default=root / PED_DIR)
    ap.add_argument(
        "--parquet",
        type=Path,
        default=root
        / f"data/release/trizod-dataset-v{ri.DATASET_VERSION}/trizod_dataset.parquet",
    )
    ap.add_argument("--out-dir", type=Path, required=True, help="results directory")
    ap.add_argument("--numbers", type=Path, help="write the macros to this .tex file")
    args = ap.parse_args(argv)
    if not args.parquet.is_file():
        raise SystemExit(
            f"{args.parquet}: no such file; pass --parquet, or set TRIZOD_DATA_ROOT to "
            "the checkout holding data/release (the record environment's data root has "
            "none)"
        )

    manifest = check_download(args.ped_dir)
    ped, pr = load_ped(args.ped_dir)
    details = detail_counts(args.ped_dir, ped)
    print(f"PED entries: {len(ped)}; with UniProt range: {pr.entry_id.nunique()}")
    tz, res = load_trizod(args.parquet)
    print(
        f"TriZOD chains: {len(tz)}; with UniProt: {tz.acc.notna().sum()}; "
        f"scored residues with a UniProt position: {len(res)}"
    )
    version = pq.read_metadata(args.parquet).metadata[b"dataset_version"].decode()

    m, pairs, res_by_acc = match_ranges(pr, ped, tz, res)
    summ = per_method(m, pairs, ped)
    covered, order_df = coverage(pr, ped, res, res_by_acc)
    exp = experimental_entries(ped, m, pairs, tz)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "per_method.csv", index=False)
    order_df.to_csv(out / "nmr_order_of_covered_residues.csv", index=False)
    exp.to_csv(out / "experimental_entries.csv")
    pairs.to_csv(out / "ped_trizod_pairs.csv", index=False)
    m.to_csv(out / "ped_ranges_matched.csv", index=False)
    text = report(version, ped, pr, tz, res, summ, covered, order_df, exp)
    (out / "overlap_summary.md").write_text(text)
    print(text)

    if args.numbers:
        M = numbers(summ, details, manifest["retrieved"])
        inputs = (
            f"PED download {args.ped_dir.name} ({len(ped):,} entries, "
            f"{sum(details.values())} detail records); release "
            f"{args.parquet.parent.name}/{args.parquet.name} (dataset {version}, "
            f"{len(tz):,} chains)"
        )
        args.numbers.parent.mkdir(parents=True, exist_ok=True)
        args.numbers.write_text(M.tex("ped_overlap.py", inputs))
        print(f"wrote {args.numbers} ({len(M.rows)} macros)")


if __name__ == "__main__":
    main()
