"""Write numbers_threshold.tex: the macros of the G-score threshold framework.

Reads results.json of scripts/validation/threshold_calibration/framework/compute.py
(--framework-dir or $TRIZOD_THRESHOLD_FRAMEWORK_DIR; there is no default run) and writes one
\\newcommand per number, so the text never types a calibration value. The run must be the
release's calibration: its input Parquet digest must equal the one in the calibration metadata
of the release (--release or $TRIZOD_RELEASE_DIR).

The framework replaces the single-cut MCC calibration at 0.40 of 16 Nov 2026: three cuts from one
rule (posterior 0.10 / 0.50 / 0.90 at the stated reference-consensus prevalence of the strict-tier
unbound chains), the consensus likelihood ratio (LR) at each published value, and a 95 % joint
cluster-bootstrap interval for everything. Estimates ("Est") are those of the primary estimator (log
LR interpolated between isotonic block midpoints); "Step" macros are the isotonic step sensitivity.
Paper values: \\thrPaperOrd / \\thrPaperBin / \\thrPaperDis, taken from the one place that sets the cuts,
scripts/figures/paper/paper_config.py (G_ORD / G_DIS / G_CONF); the script stops when the framework
was run with other paper values. \\thr<Edge>InCI says whether the paper value lies inside the 95 %
interval of its estimate (the frozen reporting rule). Convention: disordered at G >= t.

Run: uv run --with pyarrow python scripts/manuscript/threshold_numbers.py \\
         --framework-dir <framework run> --release <release dir> --out <draft>/numbers/numbers_threshold.tex
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from trizod import paths

sys.path.insert(0, str(paths.ROOT / "scripts" / "figures" / "paper"))
import paper_config as cfg  # the G-score cuts: G_ORD, G_DIS, G_CONF

CUTS = (cfg.G_ORD, cfg.G_DIS, cfg.G_CONF)
G_ORD_TXT, G_DIS_TXT, G_CONF_TXT = (f"{g:.2f}" for g in CUTS)
EDGES = (  # (tag, result key, posterior level, published value)
    ("Ord", "ordered_edge", "0.10", G_ORD_TXT),
    ("Bin", "binary_cut", "0.50", G_DIS_TXT),
    ("Dis", "disordered_edge", "0.90", G_CONF_TXT),
)
TIER_TAGS = (
    ("Unfiltered", "tier_unfiltered+"),
    ("Tolerant", "tier_tolerant+"),
    ("Moderate", "tier_moderate+"),
    ("Strict", "tier_strict+"),
    ("Cal", "analysis_set"),
    ("Train", "train"),
    ("Test", "test_trizod"),
)


def _dir(flag: Path | None) -> Path:
    v = flag or os.environ.get("TRIZOD_THRESHOLD_FRAMEWORK_DIR")
    if not v:
        raise SystemExit(
            "set --framework-dir or $TRIZOD_THRESHOLD_FRAMEWORK_DIR: there is no default framework run"
        )
    return Path(v).expanduser()


def check_release(R: dict, release: Path | None) -> None:
    """Stop unless the framework run calibrated the release: the digest of its input Parquet
    equals ``input_parquet_sha256`` of the release Parquet's calibration metadata."""
    import pyarrow.parquet as pq

    if release is None:
        raise SystemExit(
            "set --release or $TRIZOD_RELEASE_DIR (the release whose calibration this is)"
        )
    pqf = Path(release).expanduser() / "trizod_dataset.parquet"
    meta = pq.read_schema(pqf).metadata or {}
    if b"calibration" not in meta:
        raise SystemExit(f"{pqf} carries no calibration metadata")
    want = json.loads(meta[b"calibration"])["input_parquet_sha256"]
    got = R["input_sha256"]["release"]
    if got != want:
        raise SystemExit(
            f"the framework run read a Parquet with SHA-256 {got[:12]}..., the release was "
            f"calibrated on {want[:12]}...: not the release's calibration run"
        )


# ----------------------------------------------------------------------------------
# formatting: None (a value the framework could not estimate) prints as "NA"
# ----------------------------------------------------------------------------------
def num(x, d: int = 2) -> str:
    """``x`` with ``d`` decimals and a text-mode minus (``\\textminus{}``)."""
    if x is None:
        return "NA"
    s = f"{x:.{d}f}"
    return s.replace("-", "\\textminus{}") if s.startswith("-") else s


def f2(x) -> str:
    return num(x, 2)


def f3(x) -> str:
    return num(x, 3)


def pct(x, d: int = 1) -> str:
    """A fraction ``x`` in percent, without the percent sign."""
    return "NA" if x is None else num(100 * x, d)


def lr(x) -> str:
    """Likelihood ratios: 2 decimals below 1, 1 decimal below 10, else integer."""
    if x is None:
        return "NA"
    return num(x, 2 if x < 1 else 1 if x < 10 else 0)


def n(x) -> str:
    """An integer with plain thousands commas (``4,108``)."""
    return "NA" if x is None else f"{int(x):,}"


def yes(b) -> str:
    return "yes" if b else "no"


# ----------------------------------------------------------------------------------
# macro groups, in the order of numbers_threshold.tex. ``add(name, value, what)`` appends
# one macro; ``add3(name, [point, lo, hi], fmt, what)`` adds name, nameLo and nameHi.
# R is results.json, C its "calibration", E the estimators, est the primary one, cons
# its consensus pool and pc its paper-value check.
# ----------------------------------------------------------------------------------
def analysis_set_macros(add, add3, R: dict, C: dict) -> None:
    """Analysis set and references: chains, clusters, residues, AUCs, joins and hetNOE."""
    S = R["analysis_set"]
    acc = {a["step"]: a for a in S["accounting"]}
    first = S["accounting"][0]
    add(
        "nThrStrictTierChains",
        n(first["chains"]),
        f"chains scored in the calibration tier(s) ({R['settings']['tier']} and stricter)",
    )
    add(
        "nThrStrictBoundRemoved",
        n(acc.get("is_bound False", {}).get("removed")),
        "of these, bound chains removed",
    )
    add("nThrStrictStateRemoved",
        n(sum(acc.get(k, {}).get("removed", 0) for k in ("physical_state not denatured/unfolded", "cosolvent_evidence False"))),
        "removed as denatured/unfolded or with cosolvent evidence")  # fmt: skip
    add(
        "nThrCalChains",
        n(S["chains"]),
        "analysis set: unbound strict-tier chains, all splits",
    )
    add("nThrCalFitChains", n(S["fit_chains"]), "analysis set, fit (non-test) chains")
    add("nThrCalTestChains", n(S["test_chains"]), "analysis set, held-out test chains")
    pi_counts = C["counts_fit"]["PI"]
    add(
        "nThrCalFitResidues",
        n(pi_counts["residues"]),
        "scored residues of the fit chains (prevalence histogram)",
    )
    add(
        "nThrCalFitClusters",
        n(pi_counts["clusters"]),
        "sequence clusters of the fit chains (bootstrap units)",
    )
    for r in ("A", "B", "C"):
        c = C["counts_fit"][r]
        add(
            f"nThrRef{r}Chains", n(c["chains"]), f"fit chains with reference-{r} labels"
        )
        add(
            f"nThrRef{r}Clusters",
            n(c["clusters"]),
            f"sequence clusters with reference-{r} labels",
        )
        add(
            f"nThrRef{r}Residues",
            n(c["residues"]),
            f"labelled fit residues, reference {r}",
        )
        add(
            f"nThrRef{r}Positives",
            n(c["positives"]),
            f"of these disordered, reference {r}",
        )
        add(
            f"aucThrRef{r}",
            f2(C["auc"][r][0]),
            f"ROC AUC of G, reference {r} (fit residues)",
        )
        t = R.get("heldout", {}).get("test", {}).get(r, {})
        if "clusters" in t:
            add(
                f"nThrRef{r}TestClusters",
                n(t["clusters"]),
                f"held-out test clusters, reference {r}",
            )
            add(
                f"mccThrRef{r}Test",
                f3(t["MCC_binary"][0]),
                f"MCC of G >= \\thrPaperBin against reference {r}, test chains",
            )
    j = R["join"]
    add(
        "nThrJoinXrayResidues",
        n(j["xray"]["rows_joined"]),
        "X-ray/DisProt-labelled residues joined to the build (chain id + sequence)",
    )
    add(
        "nThrJoinXrayChains",
        n(j["xray"]["chains_joined"]),
        "chains with X-ray/DisProt labels joined to the build",
    )
    add(
        "nThrJoinNoeResidues",
        n(j["hetnoe"]["rows_joined"]),
        "hetNOE-labelled residues joined to the build",
    )
    add(
        "nThrNoeChains",
        n(j["hetnoe"]["chains_joined"]),
        "chains with hetNOE in the same entry (joined to the build)",
    )
    add(
        "nThrNoeResidues",
        n(j["hetnoe"]["rows_joined"]),
        "residues with hetNOE (joined to the build)",
    )
    sp = R.get("hetnoe_spearman", {})
    if "all_joined" in sp and "rho" in sp["all_joined"]:
        add3(
            "rhoThrNoe",
            [sp["all_joined"]["rho"], *sp["all_joined"]["CI"]],
            f2,
            "Spearman rho of G and hetNOE, all joined residues",
        )
    if "analysis_set_fit" in sp and "rho" in sp["analysis_set_fit"]:
        add(
            "rhoThrNoeCal",
            f2(sp["analysis_set_fit"]["rho"]),
            "Spearman rho of G and hetNOE, analysis-set fit residues",
        )


def prevalence_macros(add, add3, C: dict, cons: dict) -> None:
    """Prevalence: the stated reference-consensus pi and the alternative priors."""
    add3(
        "thrPrior",
        cons["pi"],
        f2,
        "reference-consensus prevalence pi (prior-shift MLE, strict unbound fit chains)",
    )
    add("thrPriorThree", f3(cons["pi"][0]), "the same, three decimals")
    alt = C["prior_alternatives"]
    add(
        "thrPriorRG",
        f3(alt["rogan_gladen"][0]),
        "Rogan-Gladen prevalence (numerical check of the MLE)",
    )
    if "logit_mixture" in alt:
        add(
            "thrPriorMixture",
            f3(alt["logit_mixture"][0]),
            "logit-G two-component mixture weight (the former, replaced prior)",
        )
        mx = cons["thresholds_at_alternative_priors"].get("logit_mixture", {})
        for tag, _, lev, _ in EDGES:
            if lev in mx:
                add(
                    f"thr{tag}MixturePrior",
                    f2(mx[lev]["t"]),
                    f"cut at posterior {lev} under the mixture prior",
                )


def cut_macros(add, add3, E: dict, est: str, cons: dict, pc: dict) -> None:
    """Cuts, paper values and the reporting rule."""
    for tag, key, lev, paper in EDGES:
        add(f"thrPaper{tag}", paper, f"published value at posterior {lev}")
        add3(
            f"thr{tag}Est",
            [cons["cuts"][lev]["t"], *cons["cuts"][lev]["CI"]],
            f2,
            f"G where the posterior reaches {lev} ({est})",
        )
        add(f"thr{tag}EstThree", f3(cons["cuts"][lev]["t"]), "the same, three decimals")
        st = E["step"]["consensus"]["cuts"][lev]
        add3(
            f"thr{tag}Step",
            [st["t"], *st["CI"]],
            f2,
            "the same, isotonic step estimator (sensitivity)",
        )
        add(
            f"thr{tag}InCI",
            yes(pc[key]["inside_CI"]),
            f"paper value {paper} inside the 95 % CI of its estimate",
        )
        add(
            f"thr{tag}Rule",
            f2(pc[key]["rule_value"]),
            "value under the frozen rule (paper value if inside the CI)",
        )
        add(
            f"pctThr{tag}RoundsPaper",
            pct(pc[key]["share_rounds_to_paper"], 0),
            f"% of bootstrap cuts that round (0.05) to {paper}",
        )
    add(
        "pctThrDisBootLow",
        pct(cons.get("t_dis_boot_share_le_0.60"), 0),
        "% of bootstrap disordered edges <= 0.60",
    )
    add(
        "pctThrDisBootHigh",
        pct(cons.get("t_dis_boot_share_ge_0.85"), 0),
        "% of bootstrap disordered edges >= 0.85",
    )
    lv95 = cons["cuts"].get("0.95", {})
    add("thrNinetyFiveEst", f2(lv95.get("t")), "G where the posterior reaches 0.95")
    add(
        "pctThrNinetyFiveNA",
        pct(lv95.get("NA_share"), 1),
        "% of bootstraps in which 0.95 is never reached",
    )


def likelihood_ratio_macros(add, add3, C: dict, E: dict, cons: dict) -> None:
    """LR and posterior at the published values (LR prevalence-free; posterior at the stated pi)."""
    for tag, _, lev, paper in EDGES:
        v = cons["at_paper_values"][paper]
        add3(f"thrLR{tag}", v["LR"], lr, f"consensus LR at G = {paper}")
        add3(
            f"thrPost{tag}",
            v["posterior"],
            f2,
            f"posterior P(dis | G = {paper}) at the stated prevalence \\thrPrior",
        )
        vs = E["step"]["consensus"]["at_paper_values"][paper]
        add3(
            f"thrLRStep{tag}",
            vs["LR"],
            lr,
            f"consensus LR at G = {paper}, step estimator",
        )
        for r in ("A", "B", "C"):
            add(
                f"thrLR{tag}Ref{r}",
                lr(v["LR_per_reference"][r][0]),
                f"LR of reference {r} alone at G = {paper}",
            )
        add(
            f"thrLRLevel{tag}",
            lr(cons["lr_levels_at_pi"][lev]),
            f"LR that gives posterior {lev} at the stated prevalence",
        )
    add("thrLRStrong", "18.7", "ACMG/ClinGen 'strong' odds (Tavtigian 2018)")
    add("thrLRDisAboveStrong", yes((cons["at_paper_values"][G_CONF_TXT]["LR"][1] or 0) >= 18.7),
        f"lower 95 % bound of the LR at {G_CONF_TXT} at or above 18.7")  # fmt: skip
    add3(
        "thrNeutralG",
        cons["neutral_point_LR1"],
        f2,
        "G where the consensus LR crosses 1",
    )
    ev = cons["evidence_edges"]
    for lab, tag in (
        ("supporting", "Supporting"),
        ("moderate", "Moderate"),
        ("strong", "Strong"),
    ):
        add(
            f"thrEvid{tag}G",
            f2(ev[lab]["G_ge"][0]),
            f"first G with consensus LR >= {ev[lab]['odds']}",
        )
        if ev[lab]["G_lt"][0] is not None:
            add(
                f"thrEvid{tag}OrdG",
                f2(ev[lab]["G_lt"][0]),
                f"consensus LR <= 1/{ev[lab]['odds']} below this G",
            )
    z = C["zone_lr"]["consensus"]
    for tag, zn in (
        ("Ord", "ordered"),
        ("Ind", "indeterminate"),
        ("Dis", "disordered"),
    ):
        add3(f"thrZoneLR{tag}", z[zn]["LR"], lr, f"consensus LR of the {zn} zone")
        add(
            f"thrZonePost{tag}",
            f2(z[zn]["posterior_at_pi"][0]),
            f"posterior of the {zn} zone at \\thrPrior",
        )


def sensitivity_macros(add, add3, E: dict, est: str) -> None:
    """Sensitivity: pools, hetNOE field-aware cut."""
    for pool, tag in (
        ("structural_only", "StructOnly"),
        ("hetnoe_only", "NoeOnly"),
        ("equal_ABC", "EqualW"),
        ("B_excluded", "NoB"),
        ("hetnoe_field_aware", "FieldNoe"),
    ):
        d = E[est].get(pool)
        if not d:
            continue
        for etag, _, lev, _ in EDGES:
            add3(
                f"thr{etag}{tag}",
                [d["cuts"][lev]["t"], *d["cuts"][lev]["CI"]],
                f2,
                f"cut at posterior {lev}, pool {pool}",
            )
        add(f"thrPrior{tag}", f2(d["pi"][0]), f"prevalence under pool {pool}")
    for r in ("A", "B", "C"):
        d = E[est].get(f"{r}_only") if r != "C" else E[est].get("hetnoe_only")
        if d:
            add(
                f"thrRef{r}OwnCuts",
                " / ".join(f2(d["cuts"][lev]["t"]) for _, _, lev, _ in EDGES),
                f"reference {r} alone, at its own prevalence: cuts at 0.10 / 0.50 / 0.90",
            )


def precision_check_macros(add, add3, R: dict, est: str) -> None:
    """Precision check (looser tier, own LR and prevalence)."""
    P = R.get("precision_check")
    if P:
        add("thrPrecisionTier", P["tier"], "tier of the precision check (and stricter)")
        add(
            "nThrPrecisionFitChains",
            n(P["counts_fit"]["PI"]["chains"]),
            "fit chains of the precision check",
        )
        add3(
            "thrPriorPrecision",
            P[est]["pi"],
            f2,
            "prevalence of the precision-check set",
        )
        for tag, key, _, _ in EDGES:
            add3(
                f"thr{tag}Precision",
                [P[est][key]["t"], *P[est][key]["CI"]],
                f2,
                f"cut of the precision-check set ({key})",
            )


def transport_macros(add, R: dict) -> None:
    """Transport: the same LR at other prevalences."""
    tr = {t["set"]: t for t in R.get("transport", [])}
    if "test_trizod" in tr:
        t = tr["test_trizod"]
        add(
            "thrPriorTest",
            f2(t["pi_em"]),
            "prevalence of the TriZOD test set under the calibration LR",
        )
        for tag, _, _, paper in EDGES:
            add(
                f"thrPost{tag}Test",
                f2(t[f"posterior_at_{paper}"]),
                f"posterior at G = {paper} on the TriZOD test set",
            )


def zone_share_macros(add, R: dict) -> None:
    """Zone shares per tier at the published values."""
    zs = {(z["set"], z["cuts_from"]): z for z in R.get("zone_shares", [])}
    for tag, key in TIER_TAGS:
        z = zs.get((key, "paper_values"))
        if not z:
            continue
        add(
            f"pctThrZoneOrd{tag}",
            pct(z["ordered"]),
            f"% residues G < {G_ORD_TXT}, {key}",
        )
        add(
            f"pctThrZoneInd{tag}",
            pct(z["indeterminate"]),
            f"% residues {G_ORD_TXT} <= G < {G_CONF_TXT}, {key}",
        )
        add(
            f"pctThrZoneDis{tag}",
            pct(z["disordered"]),
            f"% residues G >= {G_CONF_TXT}, {key}",
        )
        add(
            f"pctThrBinary{tag}",
            pct(z["binary_disordered"]),
            f"% residues G >= {G_DIS_TXT}, {key}",
        )


def replicate_macros(add, add3, R: dict) -> None:
    """Replicate agreement (same conditions) at the published values."""
    rp = R.get("replicates", {})
    for tag, key in (("", "analysis_set"), ("All", "all_unbound_chains")):
        v = rp.get(key, {}).get("paper_values")
        if not v:
            continue
        add3(
            f"kappaThrBin{tag}",
            v["kappa_binary"],
            f2,
            f"replicate kappa of G >= {G_DIS_TXT}, same conditions, {key}",
        )
        add(
            f"kappaThrConfident{tag}",
            f3(v["kappa_confident_only"][0]),
            "kappa among pairs with both residues in a confident zone",
        )
        add(
            f"nThrRepPairs{tag}",
            n(v["n_pairs"]),
            "same-condition replicate entry pairs",
        )
        add(f"nThrRepResiduePairs{tag}", n(v["n_residue_pairs"]), "residue pairs")
        for ztag, zn in (
            ("Ord", "ordered"),
            ("Ind", "indeterminate"),
            ("Dis", "disordered"),
        ):
            add(
                f"pctThrFlip{ztag}{tag}",
                pct(v[f"{zn}_flip"][0]),
                f"% binary-call flips between replicates, {zn} zone",
            )


def k_check_macros(add, add3, R: dict) -> None:
    """k >= 10 usage check."""
    k = R.get("k_check")
    if k:
        add("thrKCheckTier", k["tier"], "tier of the k check (and stricter)")
        add(
            "pctThrLowK",
            pct(k["share_k_lt_10"]["release_all_chains"]),
            "% of release residues with k < 10",
        )
        add(
            "pctThrLowKCal",
            pct(k["share_k_lt_10"]["analysis_set"]),
            "% of analysis-set residues with k < 10",
        )
        kr = {r["k"]: r for r in k["replicates"]}
        kz = {r["k"]: r for r in k["zone"]}
        for tag, key in (("VeryLowK", "k1-4"), ("LowK", "k1-9"), ("HighK", "k10-21")):
            add3(
                f"kappaThr{tag}",
                kr[key]["kappa_binary"],
                f2,
                f"replicate kappa at {G_DIS_TXT}, min k of the pair in {key}",
            )
            add(
                f"pctThrFlipDis{tag}",
                pct(kr[key]["disordered_flip"][0]),
                f"% flips in the disordered zone, {key}",
            )
            add(
                f"thrPostDis{tag}",
                f2(kz[key]["post_disordered_at_stated_pi"][0]),
                f"posterior of G >= {G_CONF_TXT} at \\thrPrior, {key}",
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--framework-dir", type=Path, help="output dir of framework/compute.py"
    )
    ap.add_argument(
        "--release",
        type=Path,
        default=os.environ.get("TRIZOD_RELEASE_DIR"),
        help="release dir (trizod_dataset.parquet with the calibration metadata)",
    )
    args = ap.parse_args()
    fdir = _dir(args.framework_dir)
    R = json.loads((fdir / "results.json").read_text())
    check_release(R, args.release)
    fw_paper = [f"{float(v):.2f}" for v in R["settings"]["paper_values"]]
    if fw_paper != [e[3] for e in EDGES]:
        raise SystemExit(
            f"framework paper values {fw_paper} != paper_config cuts {[e[3] for e in EDGES]}: "
            f"rerun framework/compute.py with the paper_config cuts ({fdir})"
        )
    C = R["calibration"]
    est = C["primary_estimator"]
    E = C["estimators"]
    m: list[tuple[str, str, str]] = []

    def add(name: str, value: str, what: str) -> None:
        """One macro: name, formatted value and its description."""
        m.append((name, value, what))

    def add3(name: str, v: list, fmt, what: str) -> None:
        """[point, lo, hi] -> name, nameLo, nameHi."""
        add(name, fmt(v[0]), what)
        add(f"{name}Lo", fmt(v[1]), "95 % CI, lower")
        add(f"{name}Hi", fmt(v[2]), "95 % CI, upper")

    cons = E[est]["consensus"]
    pc = C["paper_check"][est]
    analysis_set_macros(add, add3, R, C)
    prevalence_macros(add, add3, C, cons)
    cut_macros(add, add3, E, est, cons, pc)
    likelihood_ratio_macros(add, add3, C, E, cons)
    sensitivity_macros(add, add3, E, est)
    precision_check_macros(add, add3, R, est)
    transport_macros(add, R)
    zone_share_macros(add, R)
    replicate_macros(add, add3, R)
    k_check_macros(add, add3, R)

    names = [k_ for k_, _, _ in m]
    duplicates = sorted({k_ for k_ in names if names.count(k_) > 1})
    if duplicates:  # LaTeX refuses a macro defined twice
        raise SystemExit(
            f"duplicate macro names {duplicates}; {args.out} was not written"
        )
    lines = [
        "% Generated by scripts/manuscript/threshold_numbers.py -- do not edit by hand.",
        f"% Input: {fdir.name} (release {'/'.join(Path(R['inputs']['release']).parts[-3:])},"
        f" nboot {R['settings']['nboot']}, seed {R['settings']['seed']}, primary estimator {est})",
    ]
    lines += [f"\\newcommand{{\\{k_}}}{{{v}}}  % {w}" for k_, v, w in m]
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {len(m)} macros to {args.out}")
    flags = [v["flag"] for v in pc.values() if v["flag"]]
    print(
        "paper values inside their 95 % CI:", "all" if not flags else "; ".join(flags)
    )


if __name__ == "__main__":
    main()
