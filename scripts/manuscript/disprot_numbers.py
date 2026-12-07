"""Macros and the Supplementary table of the per-tier DisProt comparison.

Reads the outputs of scripts/validation/threshold_calibration/disprot_tiers.py (reference A of the
threshold framework: residues in DisProt 2026_06 disorder regions against residues resolved in
X-ray structures, per nested tier, test splits held out, joint cluster bootstrap) and writes

  numbers_disprot.tex   the macros of the Results, the Methods and Supplementary Table 15
                        (one macro per table cell)

Run:
  uv run python scripts/manuscript/disprot_numbers.py \\
      --in data/interim/disprot-tiers-2026-11-28 --draft publication/manuscript
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from texmacros import F, I, write_macros

TIERS = ("unfiltered+", "tolerant+", "moderate+", "strict")
TIER_NAME = {"unfiltered+": "Unfiltered", "tolerant+": "Tolerant", "moderate+": "Moderate",
             "strict": "Strict"}  # fmt: skip
#: Cluster-bootstrap resamples of the run: the --nboot default of disprot_tiers.py.
N_BOOTSTRAP = 1000


def rows(path: Path) -> dict:
    """Rows of ``auc_by_tier.csv`` for the nested tiers fitted on the non-test chains,
    keyed by tier (``set``); every value is the CSV's text."""
    with open(path / "auc_by_tier.csv") as fh:
        return {
            r["set"]: r
            for r in csv.DictReader(fh)
            if r["kind"] == "nested" and r["chains_in"] == "fit"
        }


def paired(path: Path) -> list:
    """Rows of ``auc_diff_vs_strict.csv``: each looser tier minus strict, paired bootstrap."""
    with open(path / "auc_diff_vs_strict.csv") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--draft", required=True, type=Path)
    a = ap.parse_args()
    R = rows(a.src)
    P = paired(a.src)

    def f(t, c, nd=2):
        """Cell ``c`` of tier ``t`` with ``nd`` decimals."""
        return F(float(R[t][c]), nd)

    src = f"src: {a.src.name}/auc_by_tier.csv (chains_in = fit)"
    loose = [float(R[t]["AUC_G"]) for t in TIERS[:3]]
    m = {
        "aucDisProtLooseMin": (
            F(min(loose)),
            "lowest AUC of G against reference A, unfiltered/tolerant/moderate",
        ),
        "aucDisProtLooseMax": (
            F(max(loose)),
            "highest AUC of G against reference A, unfiltered/tolerant/moderate",
        ),
        "aucDisProtStrict": (
            f("strict", "AUC_G"),
            "AUC of G against reference A, strict tier",
        ),
        "nDisProtChainsUnfiltered": (
            I(R["unfiltered+"]["A_chains"]),
            "reference-A chains, unfiltered tier and stricter",
        ),
        "nDisProtChainsStrict": (
            I(R["strict"]["A_chains"]),
            "reference-A chains, strict tier",
        ),
        "aucDisProtZUnfiltered": (
            f("unfiltered+", "AUC_Z"),
            "AUC of -Z against reference A, unfiltered tier and stricter",
        ),
        "aucDisProtGUnfiltered": (
            f("unfiltered+", "AUC_G"),
            "AUC of G against reference A, unfiltered tier and stricter",
        ),
        "aucDisProtGZDiff": (
            f("unfiltered+", "AUC_G_minus_Z"),
            "AUC of G minus AUC of -Z, unfiltered tier and stricter (paired)",
        ),
        "aucDisProtGZDiffLo": (
            f("unfiltered+", "AUC_G_minus_Z_lo"),
            "its 95 % CI, lower",
        ),
        "aucDisProtGZDiffHi": (
            f("unfiltered+", "AUC_G_minus_Z_hi"),
            "its 95 % CI, upper",
        ),
        "aucDisProtGZDiffKlow": (
            f("unfiltered+", "AUC_G_minus_Z_k_lt_10"),
            "G minus Z, residues with k < 10, unfiltered tier and stricter",
        ),
        "aucDisProtGZDiffKlowLo": (
            f("unfiltered+", "AUC_G_minus_Z_k_lt_10_lo"),
            "its 95 % CI, lower",
        ),
        "aucDisProtGZDiffKlowHi": (
            f("unfiltered+", "AUC_G_minus_Z_k_lt_10_hi"),
            "its 95 % CI, upper",
        ),
        "aucDisProtGZDiffKhigh": (
            f("unfiltered+", "AUC_G_minus_Z_k_ge_10", 3),
            "G minus Z, residues with k >= 10, unfiltered tier and stricter",
        ),
        "aucDisProtGZDiffKhighLo": (
            f("unfiltered+", "AUC_G_minus_Z_k_ge_10_lo", 3),
            "its 95 % CI, lower",
        ),
        "aucDisProtGZDiffKhighHi": (
            f("unfiltered+", "AUC_G_minus_Z_k_ge_10_hi", 3),
            "its 95 % CI, upper",
        ),
        "nDisProtBootstrap": (
            I(N_BOOTSTRAP),
            "bootstrap resamples of sequence clusters",
        ),
    }
    # paired bootstrap over the unfiltered+ clusters: looser tier minus strict, so strict minus
    # unfiltered is the negative (and the interval flips)
    us = next(p for p in P if p["set"] == "unfiltered+" and p["score"] == "G")
    m["aucDisProtStrictVsUnfiltered"] = (
        F(-float(us["minus_strict"])),
        "AUC of G, strict minus unfiltered (paired)",
    )
    m["aucDisProtStrictVsUnfilteredLo"] = (
        F(-float(us["minus_strict_hi"])),
        "its 95 % CI, lower",
    )
    m["aucDisProtStrictVsUnfilteredHi"] = (
        F(-float(us["minus_strict_lo"])),
        "its 95 % CI, upper",
    )

    def ci(t, c, nd=2):
        return f"{f(t, c, nd)} ({f(t, c + '_lo', nd)} to {f(t, c + '_hi', nd)})"

    # one macro per cell of the Supplementary table (\dp<Cell><Tier>), so the table rows stay
    # in supp_text.tex, readable on the review page
    for t in TIERS:
        r, T = R[t], TIER_NAME[t]
        m[f"dpChains{T}"] = (I(r["A_chains"]), f"{T}: reference-A chains")
        m[f"dpProteins{T}"] = (
            I(r["A_uniprot_accessions"]),
            f"{T}: DisProt proteins (UniProt accessions)",
        )
        m[f"dpResidues{T}"] = (
            f"{I(r['A_positives'])} / {I(r['A_negatives'])}",
            f"{T}: reference-A residues, disordered / ordered",
        )
        m[f"dpAucG{T}"] = (ci(t, "AUC_G"), f"{T}: AUC of G (95 % CI)")
        m[f"dpAucZ{T}"] = (ci(t, "AUC_Z"), f"{T}: AUC of -Z (95 % CI)")
        m[f"dpGZ{T}"] = (
            ci(t, "AUC_G_minus_Z", 3),
            f"{T}: AUC of G minus AUC of -Z, paired (95 % CI)",
        )
    header = [
        "% numbers_disprot.tex -- GENERATED by scripts/manuscript/disprot_numbers.py; do not edit.",
        "% Per-tier agreement with DisProt 2026_06 (reference A of the threshold framework),",
        f"% from data/interim/{a.src.name}/ (scripts/validation/threshold_calibration/disprot_tiers.py).",
    ]
    write_macros(a.draft / "numbers_disprot.tex", header, m, src)
    print(f"wrote {len(m)} macros into {a.draft}")


if __name__ == "__main__":
    main()
