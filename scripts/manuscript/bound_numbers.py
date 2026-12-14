#!/usr/bin/env python3
"""Write ``numbers_bound.tex``: the numbers of the bound-vs-unbound results (Fig. 4d,
Supplementary Note 8, Note 2 and 7 additions, the Methods "Bound and unbound pairs").

One ``\\newcommand`` per number, in the style of ``numbers_threshold.tex``. The Fig. 4d
numbers come from the figure's own analysis functions (``scripts/figures/paper/
fig4d_bound.py``: case drops, FUS, direction counts), so prose and artwork quote one analysis,
as ``make_numbers.py`` does. The rest ports the verified analyses of
``publication/notes/bound-unbound-research-2026-11-27/inventory/work``:

* census of bound chains and their partners (harden_C13/02_classes.py,
  harden_C15/census_c15.py; MMseqs2 50 % clusters over all distinct sequences);
* bound chains meeting the build's leakage rule against the test sets (critic/a1_leak.py);
* cytochrome c homologues without a listed heme (harden_C09/step1, step4);
* deuteration (harden_C14/c14.py, verify_C14_stats/v1.py and v2.py; deuterated chains are
  the ``construct_deut_uniform_2H`` rows of the release's ``known_issues.tsv``);
* backbone shifts of bound vs unbound chains of one sequence (critic/a2_quality.py);
* paramagnetic vs diamagnetic metal chains (critic/a4_para.py);
* chains whose partner is named only as a sample component (the release's known_issues.tsv).

The script writes only the numbers that a document of ``publication/`` uses.

Run (code checkout; another build than the build of record:
scripts/figures/paper/README.md, "Selecting the build"):
    uv run --extra figures --with pyarrow python \
        scripts/manuscript/bound_numbers.py --out-dir <draft>
"""

from __future__ import annotations

import argparse
import importlib
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from texmacros import F, I, Macros

from trizod.dataset import mmseqs
from trizod.offsets import lacs_off_ppm_col

REPO = Path(__file__).resolve().parents[2]
PAPER_DIR = REPO / "scripts" / "figures" / "paper"
POOL = ("train", "redundant", "test_trizod", "test_chezod117")


def paper(mod: str):
    """Import an analysis module of the figure generators (as make_numbers.paper)."""
    if str(PAPER_DIR) not in sys.path:
        sys.path.insert(0, str(PAPER_DIR))
    return importlib.import_module(mod)


# ----------------------------------------------------------------------------------
# formatting (numbers.tex conventions; I and F from texmacros)
# ----------------------------------------------------------------------------------
def P(x, nd: int = 0) -> str:
    """Percentage of a fraction ``x``, with the percent sign."""
    return F(100 * float(x), nd) + r"\%"


# ----------------------------------------------------------------------------------
# census (harden_C13, harden_C15)
# ----------------------------------------------------------------------------------
NONNAT_C15 = re.compile(
    r"denatur|unfold|molten|fibril|amyloid|intermediate|non-native|misfold|reduced|micelle|partially",
    re.IGNORECASE,
)
EXCL_ORDER = ("protein", "nucleic", "metal_ion", "metal_cofactor", "ligand", "mixed")


def census(fb, df: pd.DataFrame, clu_all: dict) -> dict:
    """Counts of the bound chains and their partner classes (C13), the share of mostly
    disordered native chains per class, and the free/bound sequences of native chains from
    different entries (C15). ``clu_all`` maps a sequence group to its MMseqs2 50 % cluster;
    ``_redep_pairs`` lists the (bound, free) re-deposition pairs for :func:`shift_counts`."""
    cls = fb.partner_classes(df)
    b = df[df.is_bound == True].merge(cls, on="id")  # noqa: E712
    f = df[df.is_bound == False]  # noqa: E712
    out = {
        "bound_chains": len(b),
        "bound_entries": b.entry_id.nunique(),
        "bound_seqs": b.sequence_group.nunique(),
        "bound_clusters": b.sequence_group.map(clu_all).nunique(),
        "exclusive": b.exclusive.value_counts().to_dict(),
        "primary": b.primary.value_counts().to_dict(),
        "homo_oligo_free": int((f.n_copies.fillna(1) > 1).sum()),
        "homo_oligo_free_frac": float((f.n_copies.fillna(1) > 1).mean()),
        "has_other_ligand": int(df.has_other_ligand.fillna(False).astype(bool).sum()),
    }
    # C15: native chains with >= 10 scored residues, class shares, free/bound sequences
    d = df.copy()
    exmap = {"trivial": "trivial", "none": "trivial", "self": "trivial"}
    d = d.merge(cls[["id", "exclusive"]], on="id", how="left")
    d["cls"] = d.exclusive.map(lambda x: exmap.get(x, x)).where(d.is_bound, "free")
    d["native"] = (
        ~d.physical_state.fillna("").str.contains(NONNAT_C15)
        & ~d.cosolvent_evidence.fillna(False).astype(bool)
        & ~d.membrane_mimetic_sample.fillna(False).astype(bool)
        & ~(d.pressure_bar >= fb.sp.HIGH_PRESSURE_BAR)
        & (d.sample_state_evidence != "solid")
    )
    G = [fb.sp.arr(g) for g in d.gscores]
    d["nsc"] = [int(np.isfinite(g).sum()) for g in G]
    d["fdis"] = [
        (g[np.isfinite(g)] >= fb.sp.G_DIS).mean() if np.isfinite(g).any() else np.nan
        for g in G
    ]
    d["title_key"] = (
        d.citation_title.fillna("")
        .str.lower()
        .str.replace(r"[^a-z0-9]", "", regex=True)
    )
    sc = d[d.nsc >= 10]
    scn = sc[sc.native]
    out["idp_share_native"] = {
        c: [float((x.fdis >= 0.5).mean()), len(x)]
        for c in ("free", *EXCL_ORDER)
        if len(x := scn[scn.cls == c])
    }
    cand = []
    for sg, g in sc.groupby("sequence_group"):
        bb, ff = g[g.is_bound], g[~g.is_bound]
        if len(bb) == 0 or len(ff) == 0:
            continue
        for bi in bb.itertuples():
            for fi in ff.itertuples():
                if bi.entry_id != fi.entry_id:
                    cand.append((sg, bi.id, fi.id))
    cand = pd.DataFrame(cand, columns=["sequence_group", "b", "f"])
    shd = fb.shift_dict(fb.load_shifts(set(cand.b) | set(cand.f)))
    cand["redep"] = [
        fb.is_redeposition(shd.get(a), shd.get(c))[0] for a, c in zip(cand.b, cand.f)
    ]
    info = d.set_index("id")
    for side in ("b", "f"):
        for c in ("native", "fdis", "title_key", "citation_doi"):
            cand[f"{side}_{c}"] = info.loc[cand[side], c].values
    cand["same_study"] = (
        (cand.b_title_key != "") & (cand.b_title_key == cand.f_title_key)
    ) | (cand.b_citation_doi.notna() & (cand.b_citation_doi == cand.f_citation_doi))
    red = cand[cand.redep]
    out["redep_pairs"], out["redep_seqs"] = len(red), red.sequence_group.nunique()
    kn = cand[~cand.redep & cand.b_native & cand.f_native]
    out["native_bf_seqs"] = kn.sequence_group.nunique()
    out["native_bf_seqs_same_study"] = kn[kn.same_study].sequence_group.nunique()
    out["native_bf_seqs_free_dis50"] = int(
        (kn.groupby("sequence_group").f_fdis.max() >= 0.5).sum()
    )
    out["_redep_pairs"] = red[["b", "f"]].values.tolist()
    return out


# ----------------------------------------------------------------------------------
# leakage of bound chains against the test sets (critic/a1_leak.py)
# ----------------------------------------------------------------------------------
def _fasta(pairs) -> str:
    """FASTA text of ``(id, sequence)`` pairs."""
    return "".join(f">{k}\n{v}\n" for k, v in pairs)


def _keyed_dir(fb, name: str, *parts) -> Path:
    """Cache folder ``<CACHE>/<name>_<hash of parts>`` (inputs change -> new folder)."""
    return fb.CACHE / f"{name}_{fb.text_key(*parts)}"


def leak_counts(hits, b: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Bound chains ``b`` whose sequence group meets the leakage criterion (rule 'either') with
    a test sequence of ``test``, per test set, in either search direction and in the build's
    orientation alone (bound chains as queries, ``mmseqs.FORWARD``). ``hits`` are keyed
    (bound sequence group, test sequence group), as :func:`mmseqs.search_both_directions`
    returns them."""
    leak = pd.DataFrame(
        [
            (h.train_id, h.test_id, h.direction)
            for h in hits
            if mmseqs.is_leak(h, "either")
        ],
        columns=["bsg", "tsg", "dir"],
    )
    leak["tsplit"] = leak.tsg.map(test.groupby("sequence_group").split.first())
    out = {}
    for s in ("test_trizod", "test_chezod117"):
        L = leak[leak.tsplit == s]
        Lb = L[L.dir == mmseqs.FORWARD]
        out[s] = {"bound_chains": int(b.sequence_group.isin(set(L.bsg)).sum()),
                  "test_seqs_hit": L.tsg.nunique(),
                  "bound_chains_build_dir": int(b.sequence_group.isin(set(Lb.bsg)).sum()),
                  "test_seqs_hit_build_dir": Lb.tsg.nunique(),
                  "test_seqs": test[test.split == s].sequence_group.nunique()}  # fmt: skip
    out["any_test"] = int(b.sequence_group.isin(set(leak.bsg)).sum())
    return out


def leakage(fb, df: pd.DataFrame, refresh: bool = False) -> dict:
    """Bound chains (>= 10 scored residues) meeting the build's leakage criterion against the
    test sets (``mmseqs.describe_rule('either')``), searched in both directions by
    ``mmseqs.search_both_directions``, which also checks that the search's E-value cap hides no
    alignment above the bit floor. The search runs the build's MMseqs2 (``fb.MMSEQS``, checked
    against the MANIFEST by ``fb.mmseqs_version``); its cache is keyed by that version."""
    b = df[(df.is_bound == True) & (df.n_scored >= 10)]  # noqa: E712
    test = df[df.split.isin(["test_trizod", "test_chezod117"])]

    def fa(x):
        return _fasta(
            x.drop_duplicates("sequence_group")[["sequence_group", "sequence"]].values
        )

    fb_, ft = fa(b), fa(test)
    version = fb.mmseqs_version()  # stops unless it is the build's MMseqs2
    opts = mmseqs.leakage_search_options()
    w = _keyed_dir(fb, "leak", fb_, ft, " ".join(opts), version)
    if refresh:
        shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True, exist_ok=True)
    bound_fa, test_fa = w / "bound.fa", w / "test.fa"
    bound_fa.write_text(fb_)
    test_fa.write_text(ft)
    out_tsv = w / "bt.tsv"
    # the keyed folder: same inputs and options
    if out_tsv.exists() and mmseqs.reverse_hits_path(out_tsv).exists():
        hits = mmseqs.read_both_directions(out_tsv, bound_fa, test_fa)
    else:
        with paper("paper_config").mmseqs_on_path(fb.MMSEQS, version):
            hits = mmseqs.search_both_directions(
                bound_fa, test_fa, out_tsv, w / "tmp", w / "mm.log"
            )
    return {"n_bound_scored10": len(b), **leak_counts(hits, b, test)}


# ----------------------------------------------------------------------------------
# cytochrome c homologues (harden_C09/step1_search.py, step4_unlisted_heme.py)
# ----------------------------------------------------------------------------------
# the case-study search of Supplementary Fig. S8 and make_numbers; part of the cache key
CYTC_SEARCH = paper("supp_s8_replicate_gallery").CASE_SEARCH


def cytc(fb, df: pd.DataFrame, refresh: bool = False) -> dict:
    """Release chains that the case-study search (``CYTC_SEARCH``) finds for the
    cytochrome c chain 25640_1_1_1, and how many of them are not flagged bound. The
    search is cached per inputs, options and MMseqs2 version."""
    qf = _fasta([("CytC", df.set_index("id").sequence["25640_1_1_1"])])
    tf = _fasta(zip(df.id, df.sequence))
    w = _keyed_dir(fb, "cytc", qf, tf, " ".join(CYTC_SEARCH), fb.mmseqs_version())
    if refresh:
        shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True, exist_ok=True)
    o = w / "hits.m8"
    if not o.exists():
        (w / "q.fasta").write_text(qf)
        (w / "t.fasta").write_text(tf)
        fb.run_mmseqs(
            ["easy-search", str(w / "q.fasta"), str(w / "t.fasta"), str(o), str(w / "tmp"),
             *CYTC_SEARCH, "--format-output",
             "query,target,fident,qcov,tcov,evalue,alnlen,qlen,tlen", "--threads", "8"],
            w / "mmseqs.log",
        )  # fmt: skip
    H = pd.read_csv(
        o, sep="\t", names=["q", "t", "fid", "qcov", "tcov", "e", "aln", "ql", "tl"]
    )
    x = df[df.id.isin(H.t)]
    nb = x[x.is_bound == False]  # noqa: E712
    return {
        "hits": len(x), "hits_unbound": len(nb),
        "hits_unbound_pool": int(nb.split.isin(POOL).sum()),
        "hits_unbound_train": int((nb.split == "train").sum()),
        "unbound_ids": sorted(nb.id),
    }  # fmt: skip


# ----------------------------------------------------------------------------------
# deuteration (harden_C14/c14.py, verify_C14_stats/v1.py, v2.py)
# ----------------------------------------------------------------------------------
def deuteration(fb, df: pd.DataFrame) -> dict:
    ki_path = fb.known_issues_path()
    ki = pd.read_csv(ki_path, sep="\t")
    deut = set(ki[ki.issue == "construct_deut_uniform_2H"].chain_id)
    d = df.copy()
    d["deut"] = d.id.isin(deut)
    out = {"known_issues": str(ki_path)}
    for flag, lab in ((True, "deut"), (False, "prot")):
        x = d[(d.deut == flag) & (d.lacs_off_CA_ppm != 0) & d.lacs_off_CA_ppm.notna()]
        out[f"lacs_CA_median_{lab}"] = float(x.lacs_off_CA_ppm.median())
        out[f"lacs_CA_n_{lab}"] = len(x)
    # matched pairs, symmetric selection (pair-mean G < 0.3), re-depositions removed
    d["native"] = ~d.physical_state.fillna("").str.lower().str.contains(
        "denat|unfold|molten|fibril|partial|disorder|micelle"
    ) & ~d.cosolvent_evidence.fillna(False).astype(bool)
    d["G"] = [fb.sp.arr(g) for g in d.gscores]
    d["nsc"] = [int(np.isfinite(g).sum()) for g in d.G]
    sc = d[(d.nsc >= 10) & d.native]
    grp = sc.groupby("sequence_group").filter(
        lambda g: g.deut.any() and (~g.deut).any()
    )
    shd = fb.shift_dict(fb.load_shifts(set(grp.id)))
    C = grp.set_index("id")
    rows = []
    for sg, g in grp.groupby("sequence_group"):
        for a in g[g.deut].id:
            for b in g[~g.deut].id:
                if C.at[a, "entry_id"] == C.at[b, "entry_id"]:
                    continue
                if fb.is_redeposition(shd.get(a), shd.get(b))[0]:
                    continue
                if shd.get(a) is None or shd.get(b) is None:
                    continue
                ga, gb = C.at[a, "G"], C.at[b, "G"]
                m = np.isfinite(ga) & np.isfinite(gb)
                if m.sum() < 10:
                    continue
                rows.append({"sg": sg, "dG": float(np.mean(ga[m] - gb[m])),
                             "Ga": float(ga[m].mean()), "Gb": float(gb[m].mean()),
                             "near": near_identical(shd[a], shd[b])})  # fmt: skip
    Pm = pd.DataFrame(rows)
    sym = Pm[(Pm.Ga + Pm.Gb) / 2 < 0.3]
    out["matched"] = {"n_pairs_all": len(Pm), "n_pairs_sym": len(sym),
                      "n_near_identical": int(sym.near.sum()),
                      **_boot_seq(sym[~sym.near])}  # fmt: skip
    out["matched_without_near_exclusion"] = _boot_seq(sym)
    return out


def near_identical(sa: pd.Series, sb: pd.Series) -> bool:
    """verify_C14_rev/v3.py: at least 2 of CA, CB, N, H, C (>= 5 shared shifts each) have a
    median raw difference below 0.0025 ppm (a near-copy the re-deposition rule misses)."""
    j = sa.to_frame("a").join(sb.to_frame("b"), how="inner")
    at = j.index.get_level_values("atom_id")
    n = 0
    for a in ("CA", "CB", "N", "H", "C"):
        x = j[at == a]
        if len(x) >= 5 and abs(float(np.median(x.a - x.b))) < 0.0025:
            n += 1
    return n >= 2


def _boot_seq(P: pd.DataFrame) -> dict:
    """Mean over sequences of the per-sequence mean dG; bootstrap over sequences (seed 7)."""
    x = P.groupby("sg").dG.mean().to_numpy()
    rng = np.random.default_rng(7)
    bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
    return {"n_seq": len(x), "dG": float(x.mean()),
            "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5))}  # fmt: skip


# ----------------------------------------------------------------------------------
# backbone shifts per residue, bound vs unbound (critic/a2_quality.py, label "all")
# ----------------------------------------------------------------------------------
def boot_units(units, fn, n=2000, seed=0):
    """``(fn(u), lo, hi)``: the estimate over the distinct ``units`` and its 95 % percentile
    interval over ``n`` bootstrap resamples of them (seeded; non-finite resamples dropped)."""
    rng = np.random.default_rng(seed)
    u = np.array(sorted(set(units)))
    bs = np.array([fn(rng.choice(u, len(u), replace=True)) for _ in range(n)], float)
    bs = bs[np.isfinite(bs)]
    return fn(u), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def shift_counts(fb, df: pd.DataFrame, clu_all: dict, redep: set) -> dict:
    """Backbone shifts per residue of bound minus unbound chains of one sequence (>= 10
    scored residues, different entries, no re-deposition pair of ``redep``), averaged per
    MMseqs2 50 % cluster, with a cluster bootstrap (seed 1)."""
    d = df[df.n_scored >= 10].copy()
    d["spr"] = d.total_bbshifts / d.length
    d["clu"] = d.sequence_group.map(clu_all).fillna(d.sequence_group)
    rows = []
    for sg, g in d.groupby("sequence_group"):
        B, Fr = g[g.is_bound == True], g[g.is_bound != True]  # noqa: E712
        if len(B) == 0 or len(Fr) == 0:
            continue
        okB = [i for i, e in zip(B.id, B.entry_id)
               if any(e2 != e and frozenset((i, j)) not in redep for j, e2 in zip(Fr.id, Fr.entry_id))]  # fmt: skip
        okF = [j for j, e2 in zip(Fr.id, Fr.entry_id)
               if any(e2 != e and frozenset((i, j)) not in redep for i, e in zip(B.id, B.entry_id))]  # fmt: skip
        if not okB or not okF:
            continue
        bm, fm = B[B.id.isin(okB)].spr.mean(), Fr[Fr.id.isin(okF)].spr.mean()
        rows.append({"sg": sg, "clu": g.clu.iloc[0], "diff": bm - fm, "free": fm})
    Q = pd.DataFrame(rows)
    x = Q.groupby("clu")["diff"].mean()
    e, lo, hi = boot_units(x.index, lambda u: x.loc[u].mean(), seed=1)
    return {"n_seq": len(Q), "n_clu": Q.clu.nunique(), "diff": float(e), "lo": lo, "hi": hi,
            "free_mean": float(Q.free.mean()), "pct_fewer": float(-e / Q.free.mean())}  # fmt: skip


# ----------------------------------------------------------------------------------
# paramagnetic vs diamagnetic metals (critic/a4_para.py)
# ----------------------------------------------------------------------------------
PARA = {"CU", "MN", "MN3", "NI", "CO", "GD", "TB", "DY", "YB", "TM", "CE", "PR", "ND", "SM", "EU",
        "ER", "HO", "FES", "SF4", "F3S", "[2Fe-2S]", "FE", "FE2", "FE3", "HEM_ox", "V", "CR"}  # fmt: skip
DIA = {"ZN", "CA", "MG", "CD", "LA", "LU", "CU1", "HG", "Y", "GA", "AG", "CA_2+", "NA", "K", "CS",
       "BA", "SR", "PB", "ZNH"}  # fmt: skip


def paramagnetic(fb, df: pd.DataFrame, clu_all: dict) -> dict:
    """Pairs of a paramagnetic-metal and a diamagnetic-metal chain of one sequence (different
    entries, re-depositions removed): the share of residues labelled only in the diamagnetic
    chain (``miss``) and the G change at co-scored residues (``dG``), per cluster with a
    cluster bootstrap (seed 3)."""

    def cat(m):
        if m is None:
            return None
        s = set(m)
        return "para" if s & PARA else "dia" if s & DIA else None

    d = df[df.n_scored >= 10].copy()
    d["mcat"] = d.metal_comp_ids.map(lambda m: cat(list(m)) if m is not None else None)
    d["clu"] = d.sequence_group.map(clu_all).fillna(d.sequence_group)
    G = {i: fb.sp.arr(g) for i, g in zip(d.id, d.gscores)}
    cand = []
    for sg, g in d.groupby("sequence_group"):
        Pa, Di = g[g.mcat == "para"], g[g.mcat == "dia"]
        for p in Pa.itertuples():
            for r in Di.itertuples():
                if r.entry_id != p.entry_id:
                    cand.append((sg, g.clu.iloc[0], p.id, r.id))
    shd = fb.shift_dict(fb.load_shifts({c[2] for c in cand} | {c[3] for c in cand}))
    rows = []
    for sg, clu, p, r in cand:
        if fb.is_redeposition(shd.get(p), shd.get(r))[0]:
            continue
        a, b = G[p], G[r]
        m = np.isfinite(a) & np.isfinite(b)
        ra = np.isfinite(b)
        rows.append({"sg": sg, "clu": clu,
                     "miss": np.mean(~np.isfinite(a[ra])) if ra.sum() else np.nan,
                     "dG": np.mean(a[m] - b[m]) if m.sum() >= 10 else np.nan})  # fmt: skip
    X = pd.DataFrame(rows)
    out = {"pairs": len(X), "seqs": X.sg.nunique(), "clu": X.clu.nunique()}
    for m in ("miss", "dG"):
        x = X.groupby("clu")[m].mean().dropna()
        e, lo, hi = boot_units(x.index, lambda u, x=x: x.loc[u].mean(), seed=3)
        out[m] = [float(e), lo, hi, len(x)]
    return out


# ----------------------------------------------------------------------------------
# partners named only as sample components (known_issues.tsv)
# ----------------------------------------------------------------------------------
def missed_partners(ki: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Chains whose partner the entry names only as a sample component: the
    ``is_bound_partner_not_listed`` rows of the release's known_issues.tsv, the file
    Supplementary Note 7 cites (a curated list: the chain itself, buffer and purification
    agents and partners of other samples are not in it)."""
    ids = set(ki.chain_id[ki.issue == "is_bound_partner_not_listed"])
    F = df[df.id.isin(ids)]
    assert len(F) == len(ids), sorted(ids - set(F.id))
    return {"chains": len(F), "entries": F.entry_id.nunique(),
            "train_chains": int((F.split == "train").sum()),
            "test_chains": int(F.split.str.startswith("test").sum()),
            "split": F.split.value_counts().to_dict(), "ids": sorted(F.id)}  # fmt: skip


# ----------------------------------------------------------------------------------
# macros
# ----------------------------------------------------------------------------------
CASE_DESC = {
    "FourEBP": "4E-BP1 on eIF4E (BMRB 27003/26997)",
    "RCAN": "RCAN1 on calcineurin (27801/27997)",
    "ACTR": "ACTR on the CBP NCBD (15397/5228)",
    "NTAIL": "measles NTAIL on XD (6566/6567)",
    "ProT": "prothymosin alpha on histone H1 (27215/27216)",
    "XD": "measles XD on NTAIL (6568/6569)",
}
SRC4D = "src: fig4d_bound.case_analysis"
SPAN = "UniProt span matching both chains, tags excluded"


def case_macros(M: Macros, fb, R: dict) -> None:
    """Fig. 4d case drops (free minus bound G over the shared UniProt span)."""
    T = R["cases"].set_index("case")
    for c in fb.CASES:
        r = T.loc[c.key]
        desc = CASE_DESC[c.macro]
        M.add(
            f"case{c.macro}dG",
            F(r.dG),
            f"mean drop in G (G_free - G_bound) over the {SPAN} (UniProt {r.span}), {desc}; n={r.n_scored_both} residues | {SRC4D}",
        )
        if c.key != "XD":
            M.add(
                f"case{c.macro}dGLo",
                F(r.dG_lo),
                f"95% CI low, circular block bootstrap (block 9, 10,000 reps, seed 0), {desc} | {SRC4D}",
            )
            M.add(f"case{c.macro}dGHi", F(r.dG_hi), f"95% CI high, {desc} | {SRC4D}")
        if c.key in ("4EBP1", "RCAN1", "ACTR", "NTAIL"):
            M.add(
                f"case{c.macro}dGC",
                F(r.dG_carbon),
                f"drop in G re-scored from the CA/CB/C shifts present in both chains (atom-matched), {desc}; n={r.n_carbon} | {SRC4D}",
            )


def fus_macros(M: Macros, R: dict) -> None:
    """Fig. 4d FUS zinc finger: G inside and outside, apo against Zn2+."""
    fu = R["fus"]
    f4d = paper("fig4d_bound")  # its bootstrap settings, quoted in a comment
    M.add(
        "caseFUSdGIn",
        F(fu["dG_in"]),
        f"drop in G inside the FUS zinc finger (UniProt 422-453), apo 27931 vs Zn 27932; n={fu['n_in']} | src: fig4d_bound.fus_analysis",
    )
    M.add(
        "caseFUSdGInLo",
        F(fu["dG_in_lo"]),
        f"95% CI low, circular block bootstrap (block {f4d.FUS_BLOCK}, {f4d.FUS_NBOOT:,} reps, seed {f4d.FUS_SEED}) | src: fig4d_bound.fus_analysis",
    )
    M.add(
        "caseFUSdGInHi",
        F(fu["dG_in_hi"]),
        "95% CI high | src: fig4d_bound.fus_analysis",
    )
    M.add(
        "caseFUSdGOut",
        F(fu["dG_out"]),
        f"drop in G outside the zinc finger (UniProt-mapped residues); n={fu['n_out']}, CI {fu['dG_out_lo']:.3f} to {fu['dG_out_hi']:.3f} | src: fig4d_bound.fus_analysis",
    )
    M.add(
        "caseFUSGInFree",
        F(fu["G_in_free"]),
        "mean G inside the zinc finger, apo FUS (27931) | src: fig4d_bound.fus_analysis",
    )
    M.add(
        "caseFUSGInZn",
        F(fu["G_in_zn"]),
        "mean G inside the zinc finger, FUS with Zn2+ (27932) | src: fig4d_bound.fus_analysis",
    )


def direction_macros(M: Macros, R: dict) -> None:
    """Fig. 4d direction test: net confident switches per sequence, cluster and control."""
    D = R["direction"]
    pr, nu = D["primary"], D["null"]
    src = "src: fig4d_bound.direction_analysis"
    M.add(
        "nDirSeqFwd",
        I(pr["seq_fwd"]),
        f"sequences whose net confident switches make the bound chain the ordered one | {src}",
    )
    M.add(
        "nDirSeqFlip",
        I(pr["seq_flip"]),
        f"sequences with a net confident switch (bound-unbound pairs, all controls) | {src}",
    )
    M.add(
        "nDirSeqRev",
        I(pr["seq_rev"]),
        f"sequences whose net confident switches make the free chain the ordered one | {src}",
    )
    M.add(
        "nDirSeqShort",
        I(pr["fwd_le1"]),
        f"of nDirSeqFwd, sequences whose net switch averages at most one residue per pair | {src}",
    )
    M.add(
        "medDirSeqSwitch",
        F(pr["fwd_median"], 0),
        f"median over nDirSeqFwd of the net switching residues per pair | {src}",
    )
    bi = D["primary_bin"]
    M.add(
        "nDirSeqBinFwd",
        I(bi["seq_fwd"]),
        f"as nDirSeqFwd, a switch from G >= 0.70 to G < 0.35 (binary cut) | {src}",
    )
    M.add(
        "nDirSeqBinFlip",
        I(bi["seq_flip"]),
        f"as nDirSeqFlip, a switch from G >= 0.70 to G < 0.35 (binary cut) | {src}",
    )
    lo, hi = pr["share_wilson"]
    for nm, v, lab in (("", pr["share"], "share"), ("Lo", lo, "Wilson 95% CI low"),
                       ("Hi", hi, "Wilson 95% CI high")):  # fmt: skip
        M.add(f"pctDirSeqFwd{nm}", P(v), f"nDirSeqFwd of nDirSeqFlip, {lab} | {src}")
    M.add(
        "nDirSeqTested",
        I(pr["n_seq"]),
        f"sequences with a bound-unbound pair passing the controls | {src}",
    )
    M.add(
        "nDirSeqNoFlip",
        I(pr["seq_tie"]),
        f"of these, sequences with no NET confident switch ({pr['seq_tie'] - pr['seq_none']} with forward and reverse switches that cancel; caption must say 'no net confident switch') | {src}",
    )
    M.add(
        "nDirCluFwd",
        I(pr["clu_fwd"]),
        f"MMseqs2 50% clusters (pair sequences) with a net switch towards the bound chain | {src}",
    )
    M.add("nDirCluFlip", I(pr["clu_flip"]), f"clusters with a net switch | {src}")
    M.add(
        "nDirNullFwd",
        I(nu["seq_fwd"]),
        f"unbound replicate sequences whose randomly chosen chain is the ordered one: ONE random orientation (seed 20261127, drawn over the harden_C03 pair order: all bound-unbound candidates, then all unbound-unbound), so it depends on seed and pair order; seeds 0-49 give median share {nu['seeds_0_49']['median_share']:.2f} ({nu['seeds_0_49']['min_share']:.2f} to {nu['seeds_0_49']['max_share']:.2f}; {nu['seeds_0_49']['flip_range'][0]} to {nu['seeds_0_49']['flip_range'][1]} flipping sequences) | {src}",
    )
    M.add(
        "nDirNullFlip",
        I(nu["seq_flip"]),
        f"unbound replicate sequences with a net switch | {src}",
    )
    for k, nm, lab in (("no_deut", "NoDeut", "neither sample deuterated (raw-file text)"),
                       ("nucleic", "Nuc", "nucleic-acid partners"), ("metal", "Met", "metal-ion partners")):  # fmt: skip
        M.add(f"nDir{nm}Fwd", I(D[k]["seq_fwd"]), f"as nDirSeqFwd, {lab} | {src}")
        M.add(f"nDir{nm}Flip", I(D[k]["seq_flip"]), f"as nDirSeqFlip, {lab} | {src}")


def trend_macros(M: Macros, extra: dict) -> None:
    """Supplementary Fig. S23: mean Delta G per sequence at matched shift count."""
    tr = extra["trend"]
    src = "src: supp_s23_bound_trend.analysis"
    b, f = tr["bf"], tr["ff"]
    M.add("nTrendSeqs", I(b["n_seq"]), f"sequences with a bound-unbound pair of Fig. 4d, right, sharing >= 10 residues at matched shift count | {src}")  # fmt: skip
    M.add("nTrendRepSeqs", I(f["n_seq"]), f"the same for unbound replicate pairs | {src}")  # fmt: skip
    M.add("nTrendSeqDrop", I(tr["n_more"]), f"of nTrendSeqs, sequences whose mean Delta G (free minus bound) is at least 0.1 (Supplementary Fig. S23b) | {src}")  # fmt: skip
    M.add("nTrendSeqRise", I(tr["n_less"]), f"of nTrendSeqs, sequences whose mean Delta G is at most -0.1 (Supplementary Fig. S23b) | {src}")  # fmt: skip
    for nm, e in (("", b["est"]), ("Rep", f["est"])):
        v, lo, hi = e["mean"]
        lab = "replicates" if nm else "free minus bound"
        M.add(f"dGTrend{nm}", F(v, 3), f"mean Delta G per sequence, {lab} | {src}")
        M.add(f"dGTrend{nm}Lo", F(lo, 3), f"95% CI low (cluster bootstrap), {lab} | {src}")  # fmt: skip
        M.add(f"dGTrend{nm}Hi", F(hi, 3), f"95% CI high (cluster bootstrap), {lab} | {src}")  # fmt: skip
    M.add("dGTrendMedian", F(b["median"], 3), f"median over sequences of the mean Delta G | {src}")  # fmt: skip
    M.add("pctTrendSmall", P(b["est"]["small"][0]), f"residues whose G differs by less than 0.1 | {src}")  # fmt: skip
    M.add("pctTrendSmallRep", P(f["est"]["small"][0]), f"the same for unbound replicates | {src}")  # fmt: skip


def census_macros(M: Macros, extra: dict) -> None:
    """Census of bound chains, partner classes and free/bound sequences."""
    cen = extra["census"]
    src = "src: bound_numbers.census (harden_C13/C15)"
    ex = cen["exclusive"]
    M.add(
        "nBoundEntries", I(cen["bound_entries"]), f"entries with a bound chain | {src}"
    )
    M.add(
        "nBoundSeqs",
        I(cen["bound_seqs"]),
        f"distinct sequences (sequence_group) of bound chains | {src}",
    )
    M.add(
        "nBoundClusters",
        I(cen["bound_clusters"]),
        f"MMseqs2 50% clusters (all release sequences) of bound chains | {src}",
    )
    for nm, key, lab in (("ProteinOnly", "protein", "proteins only"), ("MetalIonOnly", "metal_ion", "metal ions only"),
                         ("LigandOnly", "ligand", "organic ligands only"), ("CofactorOnly", "metal_cofactor", "metal cofactors only"),
                         ("NucleicOnly", "nucleic", "nucleic acids only"), ("Mixed", "mixed", "several kinds")):  # fmt: skip
        M.add(
            f"nBound{nm}",
            I(ex.get(key, 0)),
            f"bound chains whose partners (BMRB entity records) are {lab} | {src}",
        )
    M.add(
        "nHomoOligoFree",
        I(cen["homo_oligo_free"]),
        f"unbound chains with n_copies > 1 ({100 * cen['homo_oligo_free_frac']:.1f}% of unbound) | {src}",
    )
    M.add(
        "nHasOtherLigand",
        I(cen["has_other_ligand"]),
        f"chains with has_other_ligand True | {src}",
    )
    idp = cen["idp_share_native"]
    for nm, key in (("Free", "free"), ("Protein", "protein"), ("MetalIon", "metal_ion"), ("Ligand", "ligand"),
                    ("Cofactor", "metal_cofactor"), ("Nucleic", "nucleic")):  # fmt: skip
        v, n = idp[key]
        M.add(
            f"pctIDP{nm}",
            P(v),
            f"share of native chains (>= 10 scored residues) at least half disordered (G >= 0.35), class {key}; {100 * v:.1f}% of {n} | {src}",
        )
    M.add(
        "nFreeBoundSeqsNative",
        I(cen["native_bf_seqs"]),
        f"sequences with a native bound and a native unbound chain from different entries (>= 10 scored, re-depositions removed) | {src}",
    )
    M.add(
        "nFreeBoundSeqsSameStudy",
        I(cen["native_bf_seqs_same_study"]),
        f"of these, with a pair from one study (title or DOI) | {src}",
    )
    M.add(
        "nFreeBoundSeqsDisFree",
        I(cen["native_bf_seqs_free_dis50"]),
        f"of these, with an unbound chain at least half disordered | {src}",
    )
    M.add(
        "nBoundFreeRedepPairs",
        I(cen["redep_pairs"]),
        f"bound-unbound pairs whose backbone shifts repeat (>= 90% of >= 20 within 0.005 ppm) | {src}",
    )
    M.add(
        "nBoundFreeRedepSeqs", I(cen["redep_seqs"]), f"sequences of these pairs | {src}"
    )


def leak_macros(M: Macros, extra: dict) -> None:
    """Bound chains meeting the build's leakage rule against the TriZOD test set."""
    lk = extra["leak"]
    n = lk["test_trizod"]["bound_chains"]
    src = "src: bound_numbers.leakage (critic/a1_leak.py)"
    M.add(
        "nBoundLeakTriZODTest",
        I(n),
        f"bound chains (>= 10 scored) meeting the build's leakage rule ({mmseqs.describe_rule('either')}) against TriZOD-test, union of both search directions ({lk['test_trizod']['bound_chains_build_dir']} chains / {lk['test_trizod']['test_seqs_hit_build_dir']} test sequences in the build orientation alone); {lk['test_trizod']['test_seqs_hit']} of {lk['test_trizod']['test_seqs']} test sequences hit; {lk['any_test']} against either test set | {src}",
    )
    M.add(
        "pctBoundLeakTriZODTest",
        P(n / lk["n_bound_scored10"]),
        f"of {lk['n_bound_scored10']} bound chains with >= 10 scored residues | {src}",
    )


def cytc_macros(M: Macros, extra: dict) -> None:
    """Cytochrome c homologues without a listed heme."""
    cy = extra["cytc"]
    M.add(
        "nCytCHomologsUnbound",
        I(cy["hits_unbound"]),
        f"cytochrome c homologues (mmseqs E <= 1e-3 to 25640_1_1_1; {cy['hits']} chains) not flagged bound; {cy['hits_unbound_pool']} in a pool | src: bound_numbers.cytc (harden_C09/step4)",
    )


def deuteration_macros(M: Macros, extra: dict) -> None:
    """Deuteration: LACS CA offsets and matched deuterated/protonated pairs."""
    de = extra["deut"]
    src = "src: bound_numbers.deuteration (harden_C14, verify_C14_stats)"
    M.add(
        "lacsOffDeutMedian",
        F(de["lacs_CA_median_deut"]),
        f"median LACS CA offset (ppm) of the nDeutChainsLacsOff deuterated chains (construct_deut_uniform_2H in known_issues.tsv) with a non-zero offset, not of all deuterated chains | {src}",
    )
    M.add(
        "nDeutChainsLacsOff",
        I(de["lacs_CA_n_deut"]),
        f"deuterated chains with a non-zero LACS CA offset (the set of lacsOffDeutMedian) | {src}",
    )
    M.add(
        "lacsOffProtMedian",
        (r"\ensuremath{+}" if de["lacs_CA_median_prot"] > 0 else "")
        + F(de["lacs_CA_median_prot"]),
        f"the same for the {de['lacs_CA_n_prot']:,} other chains with a non-zero LACS CA offset | {src}",
    )
    mt, mw = de["matched"], de["matched_without_near_exclusion"]
    M.add(
        "nDeutMatchedSeqs",
        I(mt["n_seq"]),
        f"sequences with a deuterated and a protonated native chain (different entries, >= 10 co-scored) whose pair-mean G < 0.3, re-depositions and near-identical pairs (verify_C14_rev/v3.py: >= 2 atom types with median raw difference < 0.0025 ppm; {mt['n_near_identical']} pairs) removed; {mw['n_seq']} sequences, dG {mw['dG']:.3f} without the near-identical exclusion | {src}",
    )
    M.add(
        "dGDeutMatched",
        F(mt["dG"], 3),
        f"mean over these sequences of G_deut - G_prot | {src}",
    )
    M.add(
        "dGDeutMatchedLo",
        F(mt["lo"], 3),
        f"95% CI low, bootstrap over sequences (2,000, seed 7) | {src}",
    )
    M.add("dGDeutMatchedHi", F(mt["hi"], 3), f"95% CI high | {src}")


def shift_count_macros(M: Macros, extra: dict) -> None:
    """Backbone shifts per residue, bound against unbound chains of one sequence."""
    q = extra["shifts"]
    M.add(
        "pctBoundFewerShifts",
        P(q["pct_fewer"]),
        f"bound chains carry {-q['diff']:.2f} ({-q['hi']:.2f} to {-q['lo']:.2f}) fewer backbone shifts per residue than unbound chains of the same sequence (mean {q['free_mean']:.2f}); {q['n_seq']} sequences, {q['n_clu']} clusters | src: bound_numbers.shift_counts (critic/a2_quality.py)",
    )


def paramagnetic_macros(M: Macros, extra: dict) -> None:
    """Paramagnetic against diamagnetic metal chains."""
    pa = extra["para"]
    src = "src: bound_numbers.paramagnetic (critic/a4_para.py)"
    M.add(
        "pctParaMissing",
        P(pa["miss"][0]),
        f"residues labelled in the diamagnetic chain but not in the paramagnetic one; {pa['pairs']} pairs | {src}",
    )
    M.add(
        "pctParaMissingLo",
        F(100 * pa["miss"][1], 0),
        f"95% CI low (percent), bootstrap over clusters (2,000, seed 3) | {src}",
    )
    M.add(
        "pctParaMissingHi", F(100 * pa["miss"][2], 0), f"95% CI high (percent) | {src}"
    )
    M.add(
        "nParaClusters",
        I(pa["miss"][3]),
        f"MMseqs2 50% clusters of the para/dia pairs | {src}",
    )
    M.add(
        "dGParaDia",
        F(pa["dG"][0]),
        f"mean G change paramagnetic minus diamagnetic at co-scored residues (CI {pa['dG'][1]:.3f} to {pa['dG'][2]:.3f}) | {src}",
    )


def missed_partner_macros(M: Macros, extra: dict) -> None:
    """Chains whose partner the entry names only as a sample component."""
    mp = extra["missed"]
    src = "src: known_issues.tsv is_bound_partner_not_listed (bound_numbers.missed_partners)"
    M.add(
        "nMissedPartnerEntries",
        I(mp["chains"]),
        f"chains not flagged bound whose partner the entry names only as a sample component ({mp['entries']} entries; "
        + ", ".join(
            f"{k} {v}" for k, v in sorted(mp["split"].items(), key=lambda kv: -kv[1])
        )
        + ") | "
        + src,
    )
    M.add(
        "nMissedPartnerReps",
        I(mp["train_chains"]),
        f"of their chains, training representatives (split train) | {src}",
    )


def build(fb, R: dict, extra: dict) -> Macros:
    """Every macro of ``numbers_bound.tex``, in file order: the Fig. 4d analyses
    (``R``, from fig4d_bound.compute), then the analyses of this script (``extra``)."""
    M = Macros()
    case_macros(M, fb, R)
    fus_macros(M, R)
    direction_macros(M, R)
    trend_macros(M, extra)
    census_macros(M, extra)
    leak_macros(M, extra)
    cytc_macros(M, extra)
    deuteration_macros(M, extra)
    shift_count_macros(M, extra)
    paramagnetic_macros(M, extra)
    missed_partner_macros(M, extra)
    return M


def check_build(sp) -> None:
    """The build checks of the figures and make_numbers: one build (not a data root mixed
    with the record's release and log), and its Parquet the dataset version the code
    describes. The numbers never describe another release under the current version."""
    sp.pc.require_one_build(sp.B)
    ver = sp.release_version()
    sp.pc.require_current(sp.B, ver)
    if ver != sp.pc.current_version():
        raise SystemExit(
            f"the build's Parquet is dataset version {ver}, the code's release is "
            f"{sp.pc.current_version()}: the numbers would describe another release"
        )


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="directory for numbers_bound.tex (<manuscript>/numbers)",
    )
    ap.add_argument("--refresh", action="store_true", help="recompute the caches")
    args = ap.parse_args(argv)
    fb = paper("fig4d_bound")
    check_build(fb.sp)
    R = fb.compute(args.refresh)
    cols = ["id", "entry_id", "entity_id", "entity_name", "sequence", "sequence_group", "is_bound",
            "gscores", "n_scored", "physical_state", "cosolvent_evidence", "membrane_mimetic_sample",
            "pressure_bar", "sample_state_evidence", "citation_title",
            "citation_doi", "split", "length", "n_copies", "has_other_ligand", "metal_comp_ids",
            "has_metal_cofactor", lacs_off_ppm_col("CA"), "total_bbshifts"]  # fmt: skip
    df = fb.load_chains(cols)
    seqs = df.drop_duplicates("sequence_group")
    clu_all = fb.cluster50(
        dict(zip(seqs.sequence_group, seqs.sequence)), "all", args.refresh
    )
    cen = census(fb, df, clu_all)
    redep = {frozenset(p) for p in cen.pop("_redep_pairs")}
    extra = {
        "census": cen,
        "leak": leakage(fb, df, args.refresh),
        "cytc": cytc(fb, df, args.refresh),
        "deut": deuteration(fb, df),
        "shifts": shift_counts(fb, df, clu_all, redep),
        "para": paramagnetic(fb, df, clu_all),
        "missed": missed_partners(pd.read_csv(fb.known_issues_path(), sep="\t"), df),
        "trend": paper("supp_s23_bound_trend").analysis(args.refresh),
    }
    M = build(fb, R, extra)
    header = (f"release {fb.sp.PQ_DIR.name}/{fb.sp.PQ_MAIN.name} ({len(df):,} chains); "
              f"raw BMRB {fb.RAW_BMRB.name}; {fb.mmseqs_label()}; "
              "analyses of fig4d_bound.py and this script")  # fmt: skip
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "numbers_bound.tex").write_text(M.tex("bound_numbers.py", header))
    dump = {"paths": {"release": str(fb.sp.PQ_MAIN), "raw_bmrb": str(fb.RAW_BMRB),
                      "mmseqs": fb.MMSEQS},
            "fig4d": {"cases": R["cases"].to_dict(orient="records"), "fus": R["fus"],
                      "direction": R["direction"]}, **extra}  # fmt: skip
    fb.CACHE.mkdir(parents=True, exist_ok=True)  # the full dump stays out of the draft
    for kind in ("bf", "ff"):  # the per-sequence table is in S23_sequences.csv
        dump["trend"][kind].pop("seq")
    (fb.CACHE / "numbers_bound.json").write_text(
        json.dumps(dump, indent=1, default=str)
    )
    print(f"wrote {args.out_dir / 'numbers_bound.tex'} ({len(M.rows)} macros)")


if __name__ == "__main__":
    main()
