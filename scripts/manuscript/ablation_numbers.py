"""Macros of the re-referencing ablation (replicate agreement per ``--rereference-mode``).

Reads ``results.json`` of scripts/validation/rereferencing_ablation.py (the unfiltered tier
re-scored with --rereference-mode none, potenci-only and lacs; "both" is the release) and
writes

  numbers_ablation.tex   one \\newcommand per number, each with its source in a comment

Macro scheme. ``<Set>``: ``Same``, the same-condition replicate pairs of Fig. 4a (primary),
or ``Rep``, all unfiltered replicate pairs of Fig. 4b. ``<Sub>``: empty for all pairs of the
set; ``Large``, either chain carries a LACS offset >= 1 ppm on some atom type (the
pre-specified split); ``Rest``, neither does; post hoc, ``Carbon``, either chain carries a
13C LACS offset >= 1 ppm, and ``NitroOnly``, the large-offset pairs with only a 15N one.
``<Mode>``: None / PotOnly / Lacs / Both. ``<Ctr>``: BothVsNone, LacsVsNone, PotOnlyVsNone,
BothVsPotOnly, BothVsLacs (first mode minus second).

  \\nAblPairs<Set><Sub>, \\nAblSeqs<Set><Sub>, \\nAblRes<Set><Sub>   pairs, sequences, residues
  \\rAbl<Set><Sub><Mode>[Lo|Hi]      pooled residue-level r of G between replicates (95 % CI)
  \\dgAbl<Set><Sub><Mode>[Lo|Hi]     median per-pair mean |dG| (95 % CI)
  \\maeAbl<Set><Sub><Mode>[Lo|Hi]    pooled mean |dG| over residues (95 % CI)
  \\drAbl<Set><Sub><Ctr>[Lo|Hi]      paired difference in r
  \\ddgAbl<Set><Sub><Ctr>[Lo|Hi]     paired difference in the median per-pair |dG|
  \\dmaeAbl<Set><Sub><Ctr>[Lo|Hi]    paired difference in the pooled mean |dG|
  \\drAbl<Set>LargeMinusRest<Ctr>[Lo|Hi], \\drAbl<Set>CarbonMinusRest<Ctr>[Lo|Hi]
                                     that r difference between the subsets (joint bootstrap)

Run:
  uv run python scripts/manuscript/ablation_numbers.py \\
      --in data/interim/rereferencing-ablation-2026-11-28 --draft <scratch dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODES = {"none": "None", "potenci-only": "PotOnly", "lacs": "Lacs", "both": "Both"}
CONTRASTS = {
    "both - none": "BothVsNone",
    "lacs - none": "LacsVsNone",
    "potenci-only - none": "PotOnlyVsNone",
    "both - potenci-only": "BothVsPotOnly",
    "both - lacs": "BothVsLacs",
}
METRICS = {  # results key -> (macro prefix of the value, of the difference, wording)
    "r": ("rAbl", "drAbl", "pooled residue-level r of G"),
    "median_absdg": ("dgAbl", "ddgAbl", "median per-pair mean |dG|"),
    "mae": ("maeAbl", "dmaeAbl", "pooled mean |dG| over residue pairs"),
}
SETS = {"same_condition": "Same", "all_replicates": "Rep"}
# subsets per set: name -> (macro tag, path in results.json, wording)
SUBS = {
    "all": ("", ("all", "all"), ""),
    "large_offset": ("Large", ("large_offset", "large_offset"),
                     ", pairs with a LACS offset >= 1 ppm (any atom type) in either chain"),
    "rest": ("Rest", ("rest", "rest"), ", pairs without a LACS offset >= 1 ppm"),
    "c13": ("Carbon", ("offset_classes_post_hoc", "c13"),
            ", pairs with a 13C LACS offset >= 1 ppm in either chain (post hoc)"),
    "n_only": ("NitroOnly", ("offset_classes_post_hoc", "n_only"),
               ", pairs with a LACS offset >= 1 ppm on 15N only (post hoc)"),
}  # fmt: skip
SUBS_BY_SET = {
    "same_condition": ["all", "large_offset", "rest", "c13", "n_only"],
    "all_replicates": ["all", "large_offset", "rest", "c13"],
}
SET_TXT = {
    "same_condition": "same-condition replicate pairs (Fig. 4a definition)",
    "all_replicates": "all unfiltered replicate pairs (Fig. 4b definition)",
}


def num(x: float, nd: int = 3) -> str:
    s = f"{x:.{nd}f}"
    if float(s) == 0:  # no "-0.000"
        return f"{0:.{nd}f}"
    return s.replace("-", r"\ensuremath{-}") if s.startswith("-") else s


def intcomma(x) -> str:
    return f"{int(x):,}".replace(",", "{,}")


def pct(x: float, nd: int = 1) -> str:
    return f"{100 * x:.{nd}f}\\%"


def group(P: dict, sub: str) -> dict:
    """The bootstrap group of one subset in ``results.json``."""
    key, name = SUBS[sub][1]
    node = P[key] if key == name else P[key][name]
    return node["groups"][name]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--draft", required=True, type=Path, help="folder of the .tex file")
    a = ap.parse_args()
    R = json.loads((a.src / "results.json").read_text())
    src = (
        f"src: {a.src.name}/results.json (scripts/validation/rereferencing_ablation.py)"
    )
    par = R["parameters"]
    m: dict[str, tuple[str, str]] = {
        "nAblChains": (
            intcomma(R["chains"]["scored_in_every_mode"]),
            "release chains (unfiltered tier) scored in all four re-referencing modes",
        ),
        "nAblChainsRelease": (
            intcomma(R["chains"]["release"]),
            "release chains of the unfiltered tier",
        ),
        "nAblBootstrap": (
            intcomma(par["n_boot"]),
            "bootstrap resamples of sequences, shared by all modes (paired)",
        ),
        "ablLargeOffsetPpm": (
            f"{par['large_offset_ppm']:g}",
            "LACS offset (ppm) in either chain that makes a pair a large-offset pair",
        ),
    }
    for r in R["label_shift_vs_release"]:
        if r["chains"] != "all chains":
            continue
        Md = MODES[r["mode"]]
        m[f"absdgAblLabelShift{Md}"] = (
            num(r["mean_absdg_vs_both"]),
            f"mean |G({r['mode']}) - G(both)| over all residues of the release chains",
        )
        m[f"pctAblLabelFlip{Md}"] = (
            pct(r["share_residues_flip_at_G_DIS"]),
            f"residues on opposite sides of G = {par['G_DIS']} under {r['mode']} and both",
        )
    for ps, S in SETS.items():
        P = R["pair_sets"][ps]
        acc, txt0 = P["accounting"], SET_TXT[ps]
        m[f"nAblPaperPairs{S}"] = (
            intcomma(acc["n_paper_pairs"]),
            f"{txt0} as the paper draws them (release labels)",
        )
        m[f"nAblDroppedPairs{S}"] = (
            intcomma(acc["n_paper_pairs"] - acc["n_fixed_pairs"]),
            f"{txt0} dropped from the fixed set (a chain unscored in some mode, or "
            "< 10 residues co-scored in every mode)",
        )
        m[f"nAblLargeChains{S}"] = (
            intcomma(P["n_large_offset_chains"]),
            f"chains with a LACS offset >= 1 ppm among the {txt0}",
        )
        oc = P["offset_classes_post_hoc"]
        m[f"nAblCarbonPairsBothChains{S}"] = (
            intcomma(oc["c13_pairs_both_chains_flagged"]),
            f"{txt0} with a 13C LACS offset >= 1 ppm in both chains",
        )
        for sub in SUBS_BY_SET[ps]:
            Sb, _, wtxt = SUBS[sub]
            G, txt = group(P, sub), txt0 + wtxt
            m[f"nAblPairs{S}{Sb}"] = (intcomma(G["n_pairs"]), f"{txt}: pairs")
            m[f"nAblSeqs{S}{Sb}"] = (intcomma(G["n_sequences"]), f"{txt}: sequences")
            m[f"nAblRes{S}{Sb}"] = (
                intcomma(G["n_residues"]),
                f"{txt}: residue pairs co-scored in every mode",
            )
            for mode, Md in MODES.items():
                v = G["modes"][mode]
                for k, (pre, _, what) in METRICS.items():
                    m[f"{pre}{S}{Sb}{Md}"] = (num(v[k]), f"{txt}: {what}, mode {mode}")
                    m[f"{pre}{S}{Sb}{Md}Lo"] = (num(v[f"{k}_lo"]), "95 % CI, lower")
                    m[f"{pre}{S}{Sb}{Md}Hi"] = (num(v[f"{k}_hi"]), "95 % CI, upper")
            for c, Ct in CONTRASTS.items():
                for k, (_, pre, what) in METRICS.items():
                    if k != "r" and not c.endswith(" - none"):
                        continue  # |dG| differences: against none only
                    v = G["contrasts"][c][k]
                    m[f"{pre}{S}{Sb}{Ct}"] = (
                        num(v["diff"]),
                        f"{txt}: paired difference in {what}, {c}",
                    )
                    m[f"{pre}{S}{Sb}{Ct}Lo"] = (num(v["lo"]), "paired 95 % CI, lower")
                    m[f"{pre}{S}{Sb}{Ct}Hi"] = (num(v["hi"]), "paired 95 % CI, upper")
        for tag, inter, what in (
            ("LargeMinusRest", P["large_minus_rest"], "large-offset minus other pairs"),
            ("CarbonMinusRest", oc["c13_minus_rest"], "13C-offset minus other pairs (post hoc)"),
        ):  # fmt: skip
            for c, Ct in CONTRASTS.items():
                v = inter[c]["r"]
                m[f"drAbl{S}{tag}{Ct}"] = (
                    num(v["large_minus_rest"]),
                    f"{txt0}: r difference ({c}), {what} (joint sequence bootstrap)",
                )
                m[f"drAbl{S}{tag}{Ct}Lo"] = (num(v["lo"]), "95 % CI, lower")
                m[f"drAbl{S}{tag}{Ct}Hi"] = (num(v["hi"]), "95 % CI, upper")
    out = [
        "% numbers_ablation.tex -- GENERATED by scripts/manuscript/ablation_numbers.py; do not edit.",
        "% Re-referencing ablation: replicate agreement of the unfiltered labels per --rereference-mode,",
        f"% from data/interim/{a.src.name}/ (scripts/validation/rereferencing_ablation.py).",
    ]
    out += [rf"\newcommand{{\{k}}}{{{v}}} % {c} | {src}" for k, (v, c) in m.items()]
    a.draft.mkdir(parents=True, exist_ok=True)
    (a.draft / "numbers_ablation.tex").write_text("\n".join(out) + "\n")
    print(f"wrote {len(m)} macros into {a.draft / 'numbers_ablation.tex'}")


if __name__ == "__main__":
    main()
