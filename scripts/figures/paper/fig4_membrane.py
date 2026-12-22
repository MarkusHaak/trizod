#!/usr/bin/env python3
"""Fig. 4d -- alpha-synuclein folds on bicelles: one protein free and on a membrane mimetic.

New on 10 Dec 2026 (results-story redesign, author decision): the right cell of Fig. 4's
second row (``W`` x ``fig4b_pair.PANEL_H`` = 80 x 47 mm, beside Fig. 4c), under the
statement title "Membrane mimetic: α-synuclein folds on bicelles". G of alpha-synuclein
free in solution (``FREE``, BMRB 51152, solid) and on DHPC/DMPG/PIP2 bicelles
(``MEMBRANE``, BMRB 51148, dashed), both at pH 5.5 and 323 K in one study (Schwarz et al.
2023, PNAS), over residues 1-140 (the chain is the exact UniProt P37840 sequence, so chain
and UniProt numbers agree), in the profile look of Fig. 4b and 4c
(``fig4b_pair.profile_panel``). The pair differs in one recorded column,
``membrane_mimetic_sample``; the moderate and strict tiers exclude such samples.

Labels: the release Parquet's ``gscores`` (each chain's ``label_tier_source`` record,
tolerant for both chains), the label source of Fig. 4c (``fig4d_bound.case_analysis``);
Fig. 4b reads the bundle's unfiltered ``scores.json`` instead.

The pair is chosen by a rule, checked at every run (:func:`selection`): among the chains
with the exact P37840 sequence, it is the ONE pair from one study (a shared normalised
citation title or DOI, ``fig3_replicates.study_relation``) of a sample without and a sample
with a membrane mimetic (``membrane_mimetic_sample`` False / True) at identical stored pH
and temperature with ``is_bound`` False in both. Checked on the build of record (v0.4.3,
10 Dec 2026): 84 chains from 45 entries carry the exact sequence, 10 of them
membrane-mimetic. Near misses, printed and written to the numbers file:

* one study, not identical: 16300 (free) and 16302 (SLAS micelle), both pH 7.4 but 288.2 and
  298.2 K; 51152 and 50996 (SDS micelle, pH 5.5, 323 K), but 50996 is bound (its entry holds
  a second molecule);
* identical stored pH and temperature, different studies: the SDS micelle 5744 (pH 7.4,
  298 K) with the free 19337, 19350 and 27074, whose 298 K is TriZOD's default for a
  deposited 273 K placeholder (``temperature_placeholder`` True; the 19337/19350 paper
  states 15 °C), and with 50585, a solid-state fibril sample; the phospholipid sample
  53608 (pH 7.4, 281 K) with 35086-35088, which are bound (Cu(II)).

The generator fails loudly if the two chains' pH, temperature or exact sequence differ, if
either is bound, if ``membrane_mimetic_sample`` is not False for ``FREE`` and True for
``MEMBRANE``, if ``FREE`` is not P37840 at 100 % identity and coverage, or if the rule does
not select exactly this pair.

Numbers (``fig4d_membrane_numbers.json``): the ids, BMRB entries, pH and T; per chain the
mean G over residues 1-97 (``N_REGION``, the region that forms helix on lipids) and 98-140
(``TAIL``), and in 1-97 the residues with G < ``style_paper.G_DIS`` (below the binary cut,
the one line of the panel; G < ``G_ORD`` until 11 Dec 2026, author review ME-131) against
the labelled ones; the exact-sequence chains with and without a membrane mimetic, overall and
per tier (chains scored at that tier, the bundle's ``scores/<tier>/scores.json``), and
their splits (every chain but the CheZOD117 test chain is excluded from training).

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/fig4_membrane.py \\
        --out-dir <draft>/Figures/paper
Outputs: ``<out-dir>/fig4d_membrane.pdf`` (80 x 47 mm, placed at 1:1);
``<out-dir>/source_data/fig4d_membrane.csv`` (one row per residue: G and k of both chains);
``<out-dir>/fig4_data/fig4d_membrane_numbers.json``; prints the numbers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_replicates as fr
import fig4b_pair as fp
import style_paper as sp

OUT_NAME, LETTER = "fig4d_membrane", "d"
TITLE = "Membrane mimetic: α-synuclein folds on bicelles"
W = 80.0  # mm (row 2: 80 mm of Fig. 4c + 80 = 160); the height is fig4b_pair.PANEL_H
FREE, MEMBRANE = "51152_1_1_1", "51148_1_1_1"  # free; DHPC/DMPG/PIP2 bicelles
UNIPROT = "P37840"
LABELS = ("free", "on bicelles")
N_REGION, TAIL = (1, 97), (98, 140)  # residues, 1-based, inclusive
COLUMNS = ["id", "entry_id", "split", "label_tier_source", "uniprot_ids",
           "uniprot_identity", "uniprot_coverage", "ph", "temperature",
           "temperature_placeholder", "physical_state", "sample_state_evidence",
           "membrane_mimetic", "membrane_mimetic_sample", "is_bound", "citation_title",
           "citation_doi", "sequence", "gscores", "k"]  # fmt: skip


def load() -> pd.DataFrame:
    """The release chains with the exact sequence of ``FREE`` (index ``id``), after checking
    that ``FREE`` is the whole UniProt ``UNIPROT`` sequence (100 % identity and coverage)."""
    df = sp.load_main(COLUMNS)
    df["entry_id"] = df["entry_id"].astype(str)
    df = df.set_index("id")
    for cid in (FREE, MEMBRANE):
        if cid not in df.index:
            raise SystemExit(f"fig4d: {cid} is not in {sp.PQ_MAIN}")
    f = df.loc[FREE]
    if list(f.uniprot_ids) != [UNIPROT] or not (
        f.uniprot_identity == 100.0 and f.uniprot_coverage == 100.0
    ):
        raise SystemExit(
            f"fig4d: {FREE} is not {UNIPROT} at 100 % identity and coverage: "
            f"{list(f.uniprot_ids)}, {f.uniprot_identity}, {f.uniprot_coverage}"
        )
    return df[df["sequence"] == f.sequence].copy()


def check_pair(A: pd.DataFrame) -> None:
    """Fail loudly unless ``FREE`` and ``MEMBRANE`` share sequence, pH and temperature,
    neither is bound, and only ``MEMBRANE`` is a membrane-mimetic sample."""
    if MEMBRANE not in A.index:
        raise SystemExit(f"fig4d: {MEMBRANE} and {FREE} differ in sequence")
    f, m = A.loc[FREE], A.loc[MEMBRANE]
    for col in ("ph", "temperature"):
        if sp.abs_diff(f[col], m[col]) != 0:
            raise SystemExit(f"fig4d: {col} differs: {f[col]} vs {m[col]}")
    for cid, r in ((FREE, f), (MEMBRANE, m)):
        if not _is(r.is_bound, False):
            raise SystemExit(f"fig4d: {cid} is_bound = {r.is_bound}")
    for cid, r, want in ((FREE, f, False), (MEMBRANE, m, True)):
        if not _is(r.membrane_mimetic_sample, want):
            raise SystemExit(
                f"fig4d: {cid} membrane_mimetic_sample = {r.membrane_mimetic_sample}"
            )


def _is(x, want: bool) -> bool:
    """``x`` is recorded (not null) and is ``want``."""
    return not pd.isna(x) and bool(x) is want


def _text(x) -> str | None:
    """A string field for JSON: None for a missing value (NaN)."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def _flag(x) -> bool:
    """A boolean field; a missing value (null) counts as False."""
    return False if pd.isna(x) else bool(x)


def pair_table(A: pd.DataFrame) -> pd.DataFrame:
    """Every pair of an exact-sequence chain without (``free``) and one with a membrane
    mimetic (``membrane``): study relation, |dpH|, |dT|, and per chain the bound flag, the
    273 K placeholder and solid-sample evidence; ``qualifies``: one study, identical pH and
    temperature, neither bound."""
    mm = sp.membrane_sample(A)
    title = A["citation_title"].map(fr.norm_title)
    doi = A["citation_doi"].map(fr.norm_doi)
    rows = []
    for f in A.index[~mm]:
        for m in A.index[mm]:
            rf, rm = A.loc[f], A.loc[m]
            rows.append({
                "free": f, "membrane": m,
                "study": fr.study_relation(title[f], title[m], doi[f], doi[m]),
                "dph": float(sp.abs_diff(rf.ph, rm.ph)),
                "dT": float(sp.abs_diff(rf.temperature, rm.temperature)),
                "ph": [float(sp.widen(rf.ph)), float(sp.widen(rm.ph))],
                "temperature": [float(sp.widen(rf.temperature)), float(sp.widen(rm.temperature))],
                "bound": [_flag(rf.is_bound), _flag(rm.is_bound)],
                "temperature_placeholder": [_flag(rf.temperature_placeholder),
                                            _flag(rm.temperature_placeholder)],
                "solid": [rf.sample_state_evidence == "solid",
                          rm.sample_state_evidence == "solid"],
                "membrane_mimetic": _text(rm.membrane_mimetic),
            })  # fmt: skip
    P = pd.DataFrame(rows)
    P["qualifies"] = (
        (P["study"] == "within")
        & (P["dph"] == 0)
        & (P["dT"] == 0)
        & ~P["bound"].map(any)
    )
    return P


def _why_not(r) -> str:
    """Why a pair of :func:`pair_table` does not qualify, in words."""
    out = []
    if r.study != "within":
        out.append("different studies" if r.study == "across" else "study unknown")
    if r.dph:
        out.append(f"pH {r.ph[0]:g} vs {r.ph[1]:g}")
    if r.dT:
        out.append(f"T {r.temperature[0]:g} vs {r.temperature[1]:g} K")
    for cid, b in zip((r.free, r.membrane), r.bound):
        if b:
            out.append(f"{cid} bound")
    for cid, ph_ in zip((r.free, r.membrane), r.temperature_placeholder):
        if ph_:
            out.append(f"{cid} temperature_placeholder")
    for cid, s in zip((r.free, r.membrane), r.solid):
        if s:
            out.append(f"{cid} solid-state sample")
    return "; ".join(out)


def selection(A: pd.DataFrame) -> dict:
    """Check the selection rule (exactly one qualifying pair, ``FREE`` with ``MEMBRANE``)
    and list the near misses: the other one-study pairs, and the pairs from different
    studies at identical stored pH and temperature."""
    P = pair_table(A)
    q = P[P["qualifies"]]
    if list(zip(q["free"], q["membrane"])) != [(FREE, MEMBRANE)]:
        raise SystemExit(
            f"fig4d: the rule selects {list(zip(q['free'], q['membrane']))}, "
            f"not [({FREE}, {MEMBRANE})]"
        )
    near = P[
        ~P["qualifies"] & ((P["study"] == "within") | ((P.dph == 0) & (P.dT == 0)))
    ]

    def rec(r) -> dict:
        return {"free": r.free, "membrane": r.membrane, "study": r.study,
                "ph": r.ph, "temperature": r.temperature,
                "membrane_mimetic": r.membrane_mimetic, "why_not": _why_not(r)}  # fmt: skip

    return {
        "rule": "exact P37840 sequence; one study (fig3_replicates.study_relation); "
        "membrane_mimetic_sample False vs True; identical stored pH and temperature; "
        "is_bound False in both",
        "n_free_membrane_pairs": int(len(P)),
        "n_one_study_pairs": int((P["study"] == "within").sum()),
        "selected": [FREE, MEMBRANE],
        "near_misses_one_study": [
            rec(r) for r in near[near.study == "within"].itertuples()
        ],
        "near_misses_identical_conditions": [
            rec(r) for r in near[near.study != "within"].itertuples()
        ],
        "temperature_placeholder_chains": sorted(
            A.index[A["temperature_placeholder"].fillna(False).astype(bool)]
        ),
    }


def profiles(A: pd.DataFrame) -> pd.DataFrame:
    """One row per residue (1-based): amino acid, G and k of ``FREE`` and ``MEMBRANE``."""
    f, m = A.loc[FREE], A.loc[MEMBRANE]
    return pd.DataFrame({
        "residue": np.arange(1, len(f.sequence) + 1), "aa": list(f.sequence),
        f"g_{FREE}": sp.arr(f.gscores), f"k_{FREE}": np.asarray(f.k, int),
        f"g_{MEMBRANE}": sp.arr(m.gscores), f"k_{MEMBRANE}": np.asarray(m.k, int),
    })  # fmt: skip


def region_stats(Pr: pd.DataFrame, cid: str, lo: int, hi: int) -> dict:
    """Mean G over residues ``lo``-``hi`` of chain ``cid``, its labelled residues and those
    with G < G_DIS (below the binary cut; G < G_ORD until 11 Dec 2026, ME-131)."""
    g = Pr.loc[Pr.residue.between(lo, hi), f"g_{cid}"].to_numpy(float)
    ok = np.isfinite(g)
    return {"mean_G": round(float(g[ok].mean()), 4), "n_labelled": int(ok.sum()),
            "n_ordered": int((g[ok] < sp.G_DIS).sum())}  # fmt: skip


def membrane_counts(A: pd.DataFrame) -> dict:
    """Exact-sequence chains with and without a membrane mimetic, overall, per tier (chains
    scored at that tier) and by split."""
    mm = sp.membrane_sample(A)
    tiers = sp.load_tier_ids()

    def tf(sel) -> dict:
        return {"true": int((mm & sel).sum()), "false": int((~mm & sel).sum())}

    return {
        "n_chains": int(len(A)),
        "n_entries": int(A["entry_id"].nunique()),
        "all": tf(pd.Series(True, index=A.index)),
        "by_tier": {t: tf(A.index.isin(list(tiers[t]))) for t in sp.TIERS},
        "split": {s: int(n) for s, n in A["split"].value_counts().sort_index().items()},
    }


def numbers(A: pd.DataFrame, Pr: pd.DataFrame, sel: dict) -> dict:
    """``fig4d_membrane_numbers.json``."""

    def chain(cid: str, sample: str) -> dict:
        r = A.loc[cid]
        return {
            "id": cid, "bmrb": r.entry_id, "sample": sample,
            "membrane_mimetic": _text(r.membrane_mimetic), "ph": float(sp.widen(r.ph)),
            "temperature": float(sp.widen(r.temperature)),
            "label_tier_source": r.label_tier_source, "split": r.split,
            f"res_{N_REGION[0]}_{N_REGION[1]}": region_stats(Pr, cid, *N_REGION),
            f"res_{TAIL[0]}_{TAIL[1]}": region_stats(Pr, cid, *TAIL),
        }  # fmt: skip

    f = A.loc[FREE]
    return {
        "release": sp.PQ_DIR.name,
        "labels": "release Parquet gscores (label_tier_source record), as Fig. 4c",
        "uniprot": UNIPROT, "length": len(f.sequence),
        "citation_title": _text(f.citation_title), "citation_doi": _text(f.citation_doi),
        "g_ordered_below": sp.G_DIS,
        "free": chain(FREE, "free"),
        "membrane": chain(MEMBRANE, "DHPC/DMPG/PIP2 bicelles"),
        "exact_sequence_chains": membrane_counts(A),
        "selection": sel,
    }  # fmt: skip


def draw(Pr: pd.DataFrame):
    """Fig. 4d: G of ``FREE`` (solid) and ``MEMBRANE`` (dashed) over residues 1-140."""
    fig, ax = fp.profile_figure(W, LETTER, TITLE)
    n = len(Pr)
    fp.profile_panel(
        ax, Pr["residue"], Pr[f"g_{FREE}"], Pr[f"g_{MEMBRANE}"], labels=LABELS,
        xlim=(0.5, n + 0.5), xticks=[1, *range(20, n + 1, 20)],
    )  # fmt: skip
    return fig


def compute() -> tuple[pd.DataFrame, dict]:
    """``(profiles, numbers)`` of the checked pair (:func:`check_pair`, :func:`selection`):
    the panel's data, also read by ``scripts/manuscript/make_numbers.py``."""
    A = load()
    check_pair(A)
    sel = selection(A)
    Pr = profiles(A)
    return Pr, numbers(A, Pr, sel)


def main(argv=None) -> None:
    """Check the pair and the rule, write the profiles and numbers, draw the panel."""
    sp.parse_args(sp.cli(__doc__), argv)
    Pr, nums = compute()
    src = sp.out_dir("source_data")
    src.mkdir(parents=True, exist_ok=True)
    Pr.to_csv(src / "fig4d_membrane.csv", index=False, float_format="%.4f")
    out = sp.out_dir("fig4_data")
    out.mkdir(parents=True, exist_ok=True)
    (out / "fig4d_membrane_numbers.json").write_text(
        json.dumps(nums, indent=1, ensure_ascii=False, default=str)
    )
    pdf = sp.save(draw(Pr), OUT_NAME)
    print(json.dumps(nums, indent=1, ensure_ascii=False, default=str))
    print(f"wrote {pdf}", file=sys.stderr)


if __name__ == "__main__":
    main()
