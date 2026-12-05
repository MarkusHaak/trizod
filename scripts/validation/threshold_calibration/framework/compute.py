"""TriZOD G-score thresholds: one Bayesian rule for the ordered edge, the binary cut and the disordered
edge (the final recommended scheme of the 2026-11-16 soundness check), computed on any build.

Scheme
  References  A  DisProt disorder vs residues observed in X-ray structures
              B  residues missing from every covering X-ray structure vs observed ones
              C  same-entry 15N{1H} hetNOE < 0.5 at every field (sensitivity: < 0.6 above 610 MHz,
                 so nominal 600 MHz instruments count as 600 MHz)
  LR          per reference: isotonic P(pos | G) on 0.01 bins -> block odds / reference prior odds
              (Haldane 0.5), running maximum; PRIMARY = log LR interpolated linearly between block
              midpoints ("interp", thresholds on a 0.001 grid); the step function ("step") is the
              sensitivity
  Pool        consensus LR = sqrt(LR_S LR_C), LR_S = sqrt(LR_A LR_B) (weights 1/4, 1/4, 1/2: equal
              weight to structural and dynamic evidence, a choice)
  Prevalence  prior-shift MLE (Saerens EM) of the analysis set's fit chains = the reference-consensus
              prevalence pi; Rogan-Gladen (numerical check) and the logit mixture (disclosed former
              estimator) as alternatives
  Cuts        smallest G at which P = pi LR / (pi LR + 1 - pi) reaches 0.10 / 0.50 / 0.90, i.e. LR
              reaches (1/9, 1, 9) (1 - pi) / pi; disordered iff G >= t
  Uncertainty 95 % percentile intervals from a joint cluster bootstrap (sequence clusters resampled
              jointly across A, B, C and the prior chains; every step repeated)
  Set         chains whose score tier is --tier or stricter (default: the strict tier), unbound native
              solution chains only (is_bound False, not denatured/unfolded, no cosolvent evidence,
              solution, n_scored > 0, not in trizod/dataset/data/excluded_chains.tsv); test splits
              held out of the fit. The fit keeps the non-test
              chains that the release kept out of training as similar to a test chain (near-test
              chains: the sequence of a test chain or of a chain the build's leakage step removed,
              --build-dir); they are counted in results.json and left out of the fit side of the
              held-out check, so that the two sides of that comparison are disjoint. A fit chain
              without cluster_repr is its own bootstrap cluster unless a train/redundant chain has
              its sequence
  Reporting   the paper values (0.15 / 0.35 / 0.70) are kept where each lies inside the 95 % interval
              of its estimate (primary estimator); otherwise flagged, with the nearest multiple of
              0.05 inside the interval as the rule value. Posteriors are quoted only at the stated
              prevalence; the LR at each cut is prevalence-free.

Inputs (CLI flag > environment variable > default under the data root, $TRIZOD_DATA_ROOT or the
first ancestor of this file holding data/interim):
  --scored-dir     $TRIZOD_SCORED_DIR       <root>/data/interim/scored  (<tier>/scores.json)
  --release        $TRIZOD_RELEASE_PARQUET  <root>/data/processed/trizod_dataset.parquet
  --xray-labels    $TRIZOD_XRAY_LABELS      <root>/XRAY_LABELS of trizod.dataset.release_info (the dated labels)
  --xray-chains    $TRIZOD_XRAY_CHAINS      chains_filtered.parquet next to --xray-labels (label-time sequences)
  --hetnoe-labels  $TRIZOD_HETNOE_LABELS    <root>/HETNOE_LABELS of trizod.dataset.release_info
  --shifts         $TRIZOD_SHIFTS_PARQUET   trizod_shifts.parquet next to --release (identical-data
                                            re-depositions of the replicate validation)
  --build-dir      $TRIZOD_THRESHOLD_BUILD_DIR  build work dir of the same build (final_dataset/,
                                            mmseqs/); default <scored-dir>/../build
                                            (scripts/build_dataset.sh passes <out>/build)
  --bmrb-dir       $TRIZOD_THRESHOLD_BMRB_DIR   BMRB snapshot of the same build (deposited pH and
                                            temperature of the replicate validation); default
                                            <scored-dir>/../../raw/bmrb_entries
  --out            $TRIZOD_THRESHOLD_FRAMEWORK_DIR (required)
The label files come from scripts/validation/threshold_calibration/{xray,hetnoe}/; their residues are
re-joined to the build by chain id and sequence (counts in results.json["join"]).

Outputs (in --out): results.json, curves_bins.csv, curves_fine.csv, thresholds.csv, lr_at_cuts.csv,
zone_shares.csv, transport.csv, replicates.csv, replicate_kappa_curve.csv, kcheck_zone.csv,
kcheck_replicates.csv, boot_thresholds.csv, g_histogram.csv, set_accounting.csv.

Replicates (validation only; they never enter the fit): same-condition pairs of distinct entries of
one sequence, both depositing pH and temperature (scripts/figures/paper/paper_raw_scan.py
chain_deposited; the release imputes 7.0 / 298 K otherwise), without identical-data re-depositions
(scripts/figures/paper/fig3_replicates.py redeposition_pairs, the paper's one rule; author decision
N24, 19 Nov 2026), <= 20 per sequence. The deposited conditions are read from the snapshot of
--bmrb-dir (results.json records it and the digest of its BMRB_SNAPSHOT.json).
--replicates-from <run dir> re-runs only this validation (replicate agreement and the k >= 10 check
that shares its replicate groups) against the calibration of an earlier run: the run's other
outputs are copied to --out unchanged, and the estimated cuts and prevalence are read from its
results.json. Its inputs are the earlier run's, except --shifts and --bmrb-dir when given.

Run:
  uv run --extra figures --with pyarrow python \
      scripts/validation/threshold_calibration/framework/compute.py \
      --scored-dir <build>/root/data/interim/scored --build-dir <build>/build \
      --bmrb-dir <snapshot> --release <build>/parquet-uncalibrated/trizod_dataset.parquet --out <dir>
(the folders of scripts/build_dataset.sh --out <build>, which runs this as its step 3)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import inputs as inp
import thrlib as tl
from _common import data_root, optional_sha256

from trizod.dataset import release_info as ri

# published values (ordered edge, binary cut, disordered edge)
PAPER = (0.15, 0.35, 0.70)
LEVELS = (0.10, 0.50, 0.90)
SENS_LEVELS = (0.05, 0.15, 0.85, 0.95)
LEVEL_NAME = {0.10: "ordered_edge", 0.50: "binary_cut", 0.90: "disordered_edge"}
W_CONSENSUS = {"A": 0.25, "B": 0.25, "C": 0.5}
POOLS = {
    "consensus": W_CONSENSUS,
    "structural_only": {"A": 0.5, "B": 0.5},
    "hetnoe_only": {"C": 1.0},
    "A_only": {"A": 1.0},
    "B_only": {"B": 1.0},
    "equal_ABC": {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3},
    "B_excluded": {"A": 0.5, "C": 0.5},
    "hetnoe_field_aware": {"A": 0.25, "B": 0.25, "C_field": 0.5},
}
ESTIMATORS = ("interp", "step")  # primary first
# Tavtigian 2018 odds
EVIDENCE = {"supporting": 2.08, "moderate": 4.33, "strong": 18.7, "very_strong": 350.0}
RG_CUT = 0.36  # Rogan-Gladen cut of the 2026-11-16 framework (any cut works; it is a moment check)
K_STRATA = {"k1-4": (1, 4), "k1-9": (1, 9), "k10-21": (10, 21), "all": None}
# replicate pairs per sequence (as in the 2026-11-16 framework)
MAX_PAIRS_PER_SEQUENCE = 20
MIN_HELDOUT_CLUSTERS = 5  # fewer clusters of a reference: held-out check skipped
MIN_SPEARMAN_RESIDUES = 10  # fewer residues: no hetNOE-vs-G Spearman rho
# transport table: the posterior at these fixed prevalences
FIXED_PREVALENCES = (0.05, 0.10, 0.20, 0.30, 0.50)
LOG: list[str] = []


def log(*a) -> None:
    """Print the arguments as one line and keep it for log.txt."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def _path(flag, env: str, default: Path) -> Path:
    """The CLI flag if given, else the environment variable ``env``, else ``default``."""
    if flag:
        return Path(flag).expanduser()
    v = os.environ.get(env)
    return Path(v).expanduser() if v else default


def clean(o):
    """JSON-safe copy: numpy scalars/arrays to Python, NaN/inf to None, sets sorted."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, set):
        return clean(sorted(o))
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, Path):
        return str(o)
    return o


def thr_entry(t: np.ndarray, paper: float | None = None) -> dict:
    """Point estimate, CI, NA share and bootstrap SD of one threshold; rounding stability vs paper."""
    b = t[1:]
    fin = b[np.isfinite(b)]
    d = {
        "t": None if not np.isfinite(t[0]) else round(float(t[0]), 4),
        "CI": tl.ci(b, 4),
        "NA_share": round(float(np.mean(~np.isfinite(b))), 4) if len(b) else None,
        "boot_sd": round(float(np.std(fin)), 4) if len(fin) else None,
    }
    if paper is not None and len(fin):
        d["share_rounds_to_paper"] = round(float(np.mean(tl.round_to(fin) == paper)), 4)
        r5 = pd.Series(tl.round_to(fin)).value_counts(normalize=True).sort_index()
        d["rounded_distribution"] = {
            f"{k:.2f}": round(float(v), 4) for k, v in r5.items() if v >= 0.005
        }
    return d


# ----------------------------------------------------------------------------- calibration
def calibrate(name, b, chains, xray, noe, nboot, seed, full=True):
    """Fit the framework on the fit (non-test) chains of `chains`. Returns (summary, arrays)."""
    t0 = time.time()
    comps, meta = inp.components(b, chains, xray, noe, "fit")
    boot = tl.Boot(comps, nboot, seed, cuts=PAPER)
    res = {
        "counts_fit": meta,
        "n_union_clusters": boot.n_union_clusters,
        "nboot": nboot,
        "seed": seed,
    }
    res["auc"] = {
        r: tl.pt_ci(tl.auc_hist(boot.Hp[r], boot.Hn[r]), 4) for r in boot.refs
    }
    pi_rg = tl.rogan_gladen(boot, W_CONSENSUS, RG_CUT)
    pi_mix = tl.mixture_prior(boot.HL) if full else None
    res["prior_alternatives"] = {
        "rogan_gladen": tl.pt_ci(pi_rg, 4),
        "rogan_gladen_cut": RG_CUT,
    }
    if pi_mix is not None:
        res["prior_alternatives"]["logit_mixture"] = tl.pt_ci(pi_mix, 4)
    arrays = {"boot": boot}
    est_out = {}
    for est in ESTIMATORS:
        est_out[est] = {}
        for pool, w in POOLS.items():
            if not full and pool != "consensus":
                continue
            Lb, Lg, glo, Lc = boot.pooled(w, est)
            pi = tl.em_prior(Lb, boot.hG)
            post = tl.posterior(Lg, pi)
            levels = LEVELS + SENS_LEVELS
            th = {lev: tl.first_crossing(post, lev, glo) for lev in levels}
            paper_of = dict(zip(LEVELS, PAPER))
            d = {
                "pi": tl.pt_ci(pi, 4),
                "cuts": {
                    f"{lev:.2f}": thr_entry(th[lev], paper_of.get(lev))
                    for lev in levels
                },
            }
            if pool == "consensus":
                d.update(
                    consensus_details(boot, est, Lb, Lg, glo, Lc, pi, th, pi_rg, pi_mix)
                )
                arrays[est] = {
                    "Lb": Lb,
                    "Lg": Lg,
                    "glo": glo,
                    "Lc": Lc,
                    "pi": pi,
                    "post": post,
                    "th": th,
                }
            est_out[est][pool] = d
    res["estimators"] = est_out
    res["primary_estimator"] = ESTIMATORS[0]
    res["zone_lr"] = zone_lr(
        boot, est_out[ESTIMATORS[0]]["consensus"]["pi"][0], arrays[ESTIMATORS[0]]["pi"]
    )
    res["paper_check"] = paper_check(est_out)
    res["runtime_s"] = round(time.time() - t0, 1)
    c = est_out[ESTIMATORS[0]]["consensus"]
    s = est_out["step"]["consensus"]
    log(
        f"[{name}] chains fit {meta['PI']['chains']} | A {meta['A']['residues']} B {meta['B']['residues']} "
        f"C {meta['C']['residues']} res | pi {c['pi']} | interp "
        + " / ".join(
            f"{c['cuts'][f'{lv:.2f}']['t']} {c['cuts'][f'{lv:.2f}']['CI']}"
            for lv in LEVELS
        )
        + " | step "
        + " / ".join(
            f"{s['cuts'][f'{lv:.2f}']['t']} {s['cuts'][f'{lv:.2f}']['CI']}"
            for lv in LEVELS
        )
        + f" | step pi {s['pi']} [{res['runtime_s']}s]"
    )
    return res, arrays


def consensus_details(boot, est, Lb, Lg, glo, Lc, pi, th, pi_rg, pi_mix) -> dict:
    """Details of the consensus pool of one estimator: LR and posterior at the published
    values, the LR levels of the posterior levels at pi, the prevalence-free evidence edges,
    the thresholds at the alternative priors and the t_dis bootstrap shares.

    ``Lg``/``glo``: log LR on the threshold grid and the grid's lower edges; ``Lc``: log LR at
    the published values; ``pi``: (nboot + 1,) prevalence, row 0 the full data; ``th``: the
    thresholds per posterior level (:func:`calibrate`); ``pi_rg``/``pi_mix``: the
    Rogan-Gladen and logit-mixture priors (``pi_mix`` None when not computed)."""
    d = {}
    # LR and posterior (at the stated prevalence = the set's own pi) at the published values
    post_c = tl.posterior(Lc, pi)
    d["at_paper_values"] = {}
    for i, c in enumerate(PAPER):
        refs = {}
        for r in boot.refs:
            lr_r = boot.L[r][:, tl.gbin(c)] if est == "step" else boot.Lcut[r][:, i]
            refs[r] = tl.pt_ci(np.exp(lr_r), 4)
        d["at_paper_values"][f"{c:.2f}"] = {
            "LR": tl.pt_ci(np.exp(Lc[:, i]), 4),
            "posterior": tl.pt_ci(post_c[:, i], 4),
            "LR_per_reference": refs,
        }
    # LR levels that the posterior levels correspond to at pi
    p0 = pi[0]
    d["lr_levels_at_pi"] = {
        f"{lev:.2f}": round(float(lev / (1 - lev) * (1 - p0) / p0), 4) for lev in LEVELS
    }
    # prevalence-free statements: neutral point and evidence edges
    up1, _ = tl.lr_edges(Lg, glo, 1.0)
    d["neutral_point_LR1"] = tl.pt_ci(up1, 4)
    d["evidence_edges"] = {}
    for lab, o in EVIDENCE.items():
        up, dn = tl.lr_edges(Lg, glo, o)
        d["evidence_edges"][lab] = {
            "odds": o,
            "G_ge": tl.pt_ci(up, 4),
            "G_lt": tl.pt_ci(dn, 4),
        }
    # alternative priors (thresholds with the same LR)
    alts = {"rogan_gladen": pi_rg}
    if pi_mix is not None:
        alts["logit_mixture"] = pi_mix
    lo, hi = tl.ci(pi[1:])
    if lo is not None:
        alts["pi_CI_low_fixed"] = np.full(len(pi), lo)
        alts["pi_CI_high_fixed"] = np.full(len(pi), hi)
    d["thresholds_at_alternative_priors"] = {}
    for nm, pv in alts.items():
        po = tl.posterior(Lg, pv)
        d["thresholds_at_alternative_priors"][nm] = {
            "pi": tl.pt_ci(pv, 4),
            **{
                f"{lev:.2f}": thr_entry(tl.first_crossing(po, lev, glo))
                for lev in LEVELS
            },
        }
    # t_dis bootstrap shares (the soundness check's two failure directions)
    td = th[0.90][1:]
    td = td[np.isfinite(td)]
    if len(td):
        d["t_dis_boot_share_le_0.60"] = round(float(np.mean(td <= 0.60 + 1e-9)), 4)
        d["t_dis_boot_share_ge_0.85"] = round(float(np.mean(td >= 0.85 - 1e-9)), 4)
    return d


def _haldane_zone_lr(Hp, Hn, P, N, sl):
    """Zone LR per bootstrap row with the Haldane correction (0.5 added to the zone counts):
    (positives in zone ``sl`` / P) / (negatives in zone ``sl`` / N). ``Hp``, ``Hn``: (rows, NB)
    class counts; ``P``, ``N``: their row sums."""
    return (Hp[:, sl].sum(1) + 0.5) / P / ((Hn[:, sl].sum(1) + 0.5) / N)


def zone_lr(boot, pi0, pi) -> dict:
    """Haldane zone LR per reference and pooled (consensus weights) for the published zones, with the
    posterior of each zone at the stated prevalence."""
    out = {}
    logs = {}
    for r in boot.refs:
        Hp, Hn = boot.Hp[r], boot.Hn[r]
        P, N = Hp.sum(1), Hn.sum(1)
        out[r] = {}
        for zn, sl in zip(tl.ZONE_NAMES, tl.zone_slices(PAPER)):
            lr = _haldane_zone_lr(Hp, Hn, P, N, sl)
            logs[(r, zn)] = np.log(lr)
            out[r][zn] = tl.pt_ci(lr, 4)
    out["consensus"] = {}
    for zn in tl.ZONE_NAMES:
        lz = sum(w * logs[(r, zn)] for r, w in W_CONSENSUS.items())
        out["consensus"][zn] = {
            "LR": tl.pt_ci(np.exp(lz), 4),
            "posterior_at_pi": tl.pt_ci(tl.posterior(lz, pi), 4),
        }
    out["pi"] = pi0
    return out


def paper_check(est_out) -> dict:
    """Per estimator and published value: the estimated cut, its CI, whether the published
    value lies inside it, and the reporting rule's value (``thrlib.rule_value``)."""
    out = {}
    for est in ESTIMATORS:
        out[est] = {}
        c = est_out[est]["consensus"]["cuts"]
        for lev, paper in zip(LEVELS, PAPER):
            e = c[f"{lev:.2f}"]
            lo, hi = e["CI"]
            val, inside = tl.rule_value(e["t"], lo, hi, paper)
            out[est][LEVEL_NAME[lev]] = {
                "level": lev,
                "paper_value": paper,
                "estimate": e["t"],
                "CI": e["CI"],
                "inside_CI": bool(inside),
                "rule_value": val,
                "flag": None
                if inside
                else f"paper value {paper} outside the 95 % CI {e['CI']} ({est})",
                "share_rounds_to_paper": e.get("share_rounds_to_paper"),
            }
    return out


def calib_summary(res) -> dict:
    """Compact summary of a secondary calibration (precision/continuity checks)."""
    out = {"counts_fit": res["counts_fit"]}
    for est in ESTIMATORS:
        c = res["estimators"][est]["consensus"]
        out[est] = {
            "pi": c["pi"],
            **{LEVEL_NAME[lev]: c["cuts"][f"{lev:.2f}"] for lev in LEVELS},
        }
        out[est]["at_paper_values"] = c["at_paper_values"]
    out["paper_check"] = res["paper_check"]
    return out


# ----------------------------------------------------------------------------- validation
def replicate_groups(b, chains, deposited, with_k=False, redep=frozenset()):
    """Same-condition replicate pairs: distinct entries of one sequence, both in ``deposited``
    (chains whose own condition list deposits pH and temperature, :func:`deposited_ph_t`),
    |dpH| <= 0.2, |dT| <= 2 K (``fig3_replicates.condition_class`` on the rounded differences,
    ``style_paper.abs_diff``: the paper's rule, so 6.8 vs 6.6 is 0.2 apart), not an
    identical-data re-deposition (``redep``: unordered id pairs, :func:`redeposits`; dropped
    before the cap), at most :data:`MAX_PAIRS_PER_SEQUENCE` pairs per sequence (a seeded
    draw, ``default_rng(0)``).

    Returns ``(groups, n_pairs)``: per sequence the G arrays of its co-scored residue pairs
    ``(A, B)`` (with ``with_k``, also their shift counts ``(A, B, KA, KB)``), and the number of
    chain pairs."""
    fr = _fig3_replicates()

    def same(r, s) -> bool:
        dph = float(fr.sp.abs_diff(r["ph"], s["ph"]))
        dT = float(fr.sp.abs_diff(r["temperature"], s["temperature"]))
        return fr.condition_class(dph, dT) == "same"

    ch = b.rel[b.rel.id.isin(chains)]
    sub = np.random.default_rng(0)
    groups, n_pairs = [], 0
    for _s, grp in ch.groupby("sequence", sort=True):
        rows = grp.drop_duplicates("entry_id")[["id", "ph", "temperature"]].to_dict(
            "records"
        )
        if len(rows) < 2:
            continue
        ok = [
            r["id"] in deposited
            and np.isfinite(r["ph"])
            and np.isfinite(r["temperature"])
            for r in rows
        ]
        pairs = [
            (i, j)
            for i in range(len(rows))
            for j in range(i + 1, len(rows))
            if ok[i]
            and ok[j]
            and same(rows[i], rows[j])
            and frozenset((rows[i]["id"], rows[j]["id"])) not in redep
        ]
        if not pairs:
            continue
        if len(pairs) > MAX_PAIRS_PER_SEQUENCE:
            pairs = [
                pairs[x]
                for x in sub.choice(len(pairs), MAX_PAIRS_PER_SEQUENCE, replace=False)
            ]
        A, B, KA, KB = [], [], [], []
        for i, j in pairs:
            gi, gj = b.G[rows[i]["id"]], b.G[rows[j]["id"]]
            m = np.isfinite(gi) & np.isfinite(gj)
            A.append(gi[m])
            B.append(gj[m])
            KA.append(b.K[rows[i]["id"]][m])
            KB.append(b.K[rows[j]["id"]][m])
        A, B = np.concatenate(A), np.concatenate(B)
        if len(A):
            groups.append(
                (A, B, np.concatenate(KA), np.concatenate(KB)) if with_k else (A, B)
            )
            n_pairs += len(pairs)
    return groups, n_pairs


def _fig3_replicates():
    """``scripts/figures/paper/fig3_replicates.py``: the paper's one re-deposition rule (it also
    imports style_paper, i.e. matplotlib)."""
    paper = Path(__file__).resolve().parents[3] / "figures" / "paper"
    if str(paper) not in sys.path:
        sys.path.insert(0, str(paper))
    import fig3_replicates as fr

    return fr


def redeposits(b, shifts: Path) -> frozenset:
    """Identical-data re-depositions among the release chains
    (``fig3_replicates.redeposition_pairs``)."""
    return _fig3_replicates().redeposition_pairs(b.rel, shifts)


def deposited_ph_t(b, bmrb_dir: Path) -> frozenset:
    """Chains whose own sample-condition list deposits both pH and temperature
    (``paper_raw_scan.chain_deposited``, the paper's definition, as in
    ``fig3_replicates.condition_pairs``). The release fills a missing value with 7.0 / 298 K, so
    its ph and temperature columns alone cannot tell a deposited value from a default.

    ``bmrb_dir``: the snapshot of the build, scanned in place of the paper configuration's
    (``style_paper.RAW_BMRB``)."""
    bmrb_dir = Path(bmrb_dir)
    if not bmrb_dir.is_dir():
        raise SystemExit(
            f"no BMRB snapshot at {bmrb_dir}: pass --bmrb-dir, the snapshot of the build"
        )
    rs = _fig3_replicates().rs
    dep = rs.chain_deposited(b.rel.entry_id, b.rel.st_id, raw_dir=bmrb_dir)
    return frozenset(c for c, d in zip(b.rel.id, dep) if d["ph"] and d["temperature"])


def redep_rule() -> dict:
    """The re-deposition rule's parameters, for results.json."""
    fr = _fig3_replicates()
    return {
        "source": "scripts/figures/paper/fig3_replicates.py redeposition_pairs",
        "min_shared_backbone_shifts": fr.REDEP_MIN_SHARED,
        "min_agreeing_fraction": fr.REDEP_FRAC,
        "tolerance_ppm": fr.REDEP_TOL_PPM,
    }


def heldout(b, chains, xray, noe, cuts, pi, nboot, rng) -> dict:
    """Per reference on fit and on held-out test chains: zone LR (Haldane 0.5, unlike the 2026-11-16
    framework, so that empty zones in a replicate stay finite), zone posterior at pi, MCC at the binary
    cut, AUC (independent cluster bootstrap per reference). The fit side leaves out the near-test
    chains (Build.set_near_test), so that no fit chain meets the leakage criterion against a test
    chain."""
    out = {
        "cuts": list(cuts),
        "pi": pi,
        "fit_side": "fit chains without the near-test chains",
        "near_test_chains_left_out": sum(1 for c in chains if c in b.near_test),
    }
    for which in ("fit", "test"):
        comps, _ = inp.components(b, chains, xray, noe, which, exclude_near_test=True)
        out[which] = {}
        for nm in ("A", "B", "C"):
            uk, pos, neg = comps[nm]
            if len(uk) < MIN_HELDOUT_CLUSTERS:
                out[which][nm] = {"skipped_clusters": len(uk)}
                continue
            W = tl.boot_weights(len(uk), nboot, rng)
            Hp, Hn = W @ pos, W @ neg
            P, N = Hp.sum(1), Hn.sum(1)
            d = {
                "clusters": len(uk),
                "residues": int(pos.sum() + neg.sum()),
                "positives": int(pos.sum()),
            }
            for zn, sl in zip(tl.ZONE_NAMES, tl.zone_slices(cuts)):
                lr = _haldane_zone_lr(Hp, Hn, P, N, sl)
                d[f"LR_{zn}"] = tl.pt_ci(lr, 4)
                d[f"post_{zn}"] = tl.pt_ci(lr * pi / (lr * pi + 1 - pi), 4)
            tp, fp, fn, tn = tl.binary_counts(Hp, Hn, P, N, cuts[1])
            d["MCC_binary"] = tl.pt_ci(tl.mcc(tp, fp, fn, tn), 4)
            d["AUC"] = tl.pt_ci(tl.auc_hist(Hp, Hn), 4)
            out[which][nm] = d
    return out


def kcheck(
    b, kset, xray, noe, pi_stated, nboot, seed, groups_k
) -> tuple[dict, list, list]:
    """k >= 10 usage check: per stratum of the shift count k, the consensus zone LR / posterior at the
    stated prevalence (joint cluster bootstrap on the k-check set), and replicate agreement by the
    smaller k of the residue pair."""
    zrows, rrows = [], []
    for nm, kr in K_STRATA.items():
        comps, meta = inp.components(b, kset, xray, noe, "fit", krange=kr)
        bt = tl.Boot(comps, nboot, seed, curves=False)
        row = {
            "k": nm,
            "residues_fit": meta["PI"]["residues"],
            **{f"n_{r}": meta[r]["residues"] for r in "ABC"},
        }
        row.update({f"clusters_{r}": meta[r]["clusters"] for r in "ABC"})
        logs = {}
        for r in ("A", "B", "C"):
            Hp, Hn = bt.Hp[r], bt.Hn[r]
            P, N = Hp.sum(1), Hn.sum(1)
            for zn, sl in zip(tl.ZONE_NAMES, tl.zone_slices(PAPER)):
                with np.errstate(divide="ignore", invalid="ignore"):
                    logs[(r, zn)] = np.log(_haldane_zone_lr(Hp, Hn, P, N, sl))
        for zn in tl.ZONE_NAMES:
            lz = sum(w * logs[(r, zn)] for r, w in W_CONSENSUS.items())
            row[f"LR_{zn}"] = tl.pt_ci(np.exp(lz), 4)
            row[f"post_{zn}_at_stated_pi"] = tl.pt_ci(tl.posterior(lz, pi_stated), 4)
            row[f"share_{zn}"] = round(
                float(bt.hG[0][tl.zone_slices(PAPER)[tl.ZONE_NAMES.index(zn)]].sum()), 4
            )
        zrows.append(row)
        lo, hi = kr if kr is not None else (0, 99)
        sub = []
        for A, B, KA, KB in groups_k:
            km = np.minimum(KA, KB)
            s = (km >= lo) & (km <= hi)
            sub.append((A[s], B[s]))
        rs = tl.replicate_summary(sub, PAPER, nboot, np.random.default_rng(seed + 1))
        rrows.append({"k": nm, **rs})
    summ = {"stated_pi": pi_stated, "zone": zrows, "replicates": rrows}
    return summ, zrows, rrows


def spearman_boot(df, nboot, rng) -> dict:
    """Spearman rho between G and the hetNOE value (``df``: columns G, val, ckey, id) with a
    95 % interval from a cluster bootstrap of the ``ckey`` clusters; below
    :data:`MIN_SPEARMAN_RESIDUES` residues only the residue count."""
    if len(df) < MIN_SPEARMAN_RESIDUES:
        return {"n": len(df)}
    G, V = df.G.to_numpy(), df.val.to_numpy()
    cl, inv = np.unique(df.ckey.astype(str).to_numpy(), return_inverse=True)
    W = tl.boot_weights(len(cl), nboot, rng)[1:].astype(int)
    bs = []
    for w in W:
        sel = np.repeat(np.arange(len(G)), w[inv])
        bs.append(spearmanr(G[sel], V[sel]).statistic)
    return {
        "rho": round(float(spearmanr(G, V).statistic), 4),
        "CI": tl.ci(bs, 4),
        "residues": len(df),
        "chains": int(df.id.nunique()),
        "clusters": len(cl),
    }


# ----------------------------------------------------------------------------- outputs
def curves_tables(arrays, out: Path) -> None:
    """Write curves_bins.csv (per 0.01 bin: class counts, step log LR and posterior per
    reference and pooled), curves_fine.csv (per 0.001 cell: the interpolated estimator) and
    boot_thresholds.csv (pi and the cuts of every bootstrap replicate) of the main calibration
    (``arrays`` of :func:`calibrate`)."""
    boot = arrays["boot"]

    def band(x, prefix):
        """Row 0 of ``x`` and the 95 % percentile band of the bootstrap rows."""
        with np.errstate(invalid="ignore"):
            return {
                prefix: x[0],
                f"{prefix}_lo": np.nanpercentile(x[1:], 2.5, 0),
                f"{prefix}_hi": np.nanpercentile(x[1:], 97.5, 0),
            }

    st, it = arrays["step"], arrays["interp"]
    cols = {"G_lo": tl.EDGES, "G_mid": tl.XC, "n_fit_residues": boot.HG[0]}
    for r in boot.refs:
        cols[f"n_pos_{r}"] = boot.Hp[r][0]
        cols[f"n_neg_{r}"] = boot.Hn[r][0]
        cols.update(band(boot.L[r], f"logLR_step_{r}"))
        cols.update(band(tl.posterior(boot.L[r], st["pi"]), f"post_step_{r}"))
    cols.update(band(st["Lg"], "logLR_step"))
    cols.update(band(st["post"], "post_step"))
    cols.update(band(it["Lb"], "logLR_interp"))
    pd.DataFrame(cols).to_csv(out / "curves_bins.csv", index=False, float_format="%.6g")
    cols = {"G_lo": tl.FINE_LO, "G": tl.FINE}
    for r in boot.refs:
        cols.update(band(boot.Lfine[r], f"logLR_{r}"))
        cols.update(band(tl.posterior(boot.Lfine[r], it["pi"]), f"post_{r}"))
    cols.update(band(it["Lg"], "logLR"))
    cols.update(band(it["post"], "post"))
    pd.DataFrame(cols).to_csv(out / "curves_fine.csv", index=False, float_format="%.6g")
    rows = {"replicate": np.arange(1, boot.nboot + 1)}
    for est in ESTIMATORS:
        rows[f"pi_{est}"] = arrays[est]["pi"][1:]
        for lev in LEVELS:
            rows[f"{LEVEL_NAME[lev]}_{est}"] = arrays[est]["th"][lev][1:]
    pd.DataFrame(rows).to_csv(
        out / "boot_thresholds.csv", index=False, float_format="%.6g"
    )


def _threshold_row(set_name, est, pool, prior, pi, lev, e) -> dict:
    """One row of thresholds.csv: the threshold entry ``e`` (:func:`thr_entry`) at posterior
    level ``lev`` under the prior ``pi`` ([pt, lo, hi])."""
    return {
        "set": set_name,
        "estimator": est,
        "pool": pool,
        "prior": prior,
        "pi": pi[0],
        "pi_lo": pi[1],
        "pi_hi": pi[2],
        "level": lev,
        "t": e["t"],
        "t_lo": e["CI"][0],
        "t_hi": e["CI"][1],
        "NA_share": e["NA_share"],
        "boot_sd": e["boot_sd"],
    }


def thresholds_table(res, set_name) -> list:
    """Rows of thresholds.csv for one calibration (:func:`calibrate`): every estimator, pool and
    posterior level at the set's own prevalence (prior "pi_em"), then the consensus thresholds
    at the alternative priors."""
    rows = []
    for est, pools in res["estimators"].items():
        for pool, d in pools.items():
            for lev, e in d["cuts"].items():
                rows.append(
                    _threshold_row(set_name, est, pool, "pi_em", d["pi"], lev, e)
                )
            for prior, alt in d.get("thresholds_at_alternative_priors", {}).items():
                for lev in (f"{x:.2f}" for x in LEVELS):
                    e = alt[lev]
                    rows.append(
                        _threshold_row(set_name, est, pool, prior, alt["pi"], lev, e)
                    )
    return rows


def flat(prefix, v) -> dict:
    """[pt, lo, hi] -> three columns."""
    if isinstance(v, list) and len(v) == 3:
        return {prefix: v[0], f"{prefix}_lo": v[1], f"{prefix}_hi": v[2]}
    return {prefix: v}


def _point(v):
    """The point estimate of a [pt, lo, hi] list; any other value unchanged."""
    return v if not isinstance(v, list) else v[0]


def replicate_validation(
    a, b, S, base_all, xray, noe, ids, cuts_est, pi0, redep, deposited
):
    """Replicate agreement between same-condition entries (analysis set; all unbound chains) at the
    paper values and the estimated cuts, its kappa curve, and the k >= 10 usage check that shares the
    replicate groups; writes replicates.csv, replicate_kappa_curve.csv, kcheck_zone.csv and
    kcheck_replicates.csv. ``redep``: identical-data re-depositions, never a replicate pair;
    ``deposited``: chains that deposit pH and temperature (only these pair).
    Returns (results["replicates"], results["k_check"])."""
    # replicate agreement (same conditions): strict set and all unbound chains
    reps = {
        "rule_conditions": "both chains deposit pH and temperature "
        "(scripts/figures/paper/paper_raw_scan.py chain_deposited); |dpH| <= 0.2, |dT| <= 2 K",
        "n_chains_depositing_ph_and_t_release": len(deposited),
        "rule_redepositions": redep_rule(),
        "n_redeposition_pairs_release": len(redep),
    }
    rep_rows, kc_rows = [], []
    grid = np.round(np.arange(1, 100) / 100, 2)
    for setname, ids_ in (("analysis_set", S), ("all_unbound_chains", base_all)):
        groups, n_pairs = replicate_groups(b, ids_, deposited, redep=redep)
        reps[setname] = {"n_pairs": n_pairs}
        for lab, cuts in (("paper_values", PAPER), ("estimated_cuts", cuts_est)):
            if any(c is None for c in cuts):
                continue
            rs = tl.replicate_summary(
                groups, cuts, a.nboot, np.random.default_rng(a.seed + 1)
            )
            rs["n_pairs"] = n_pairs
            reps[setname][lab] = rs
            rep_rows.append(
                {
                    "set": setname,
                    "cuts_from": lab,
                    **{k: _point(v) for k, v in rs.items() if k != "cuts"},
                    "cuts": "/".join(f"{c:.3f}" for c in cuts),
                    "kappa_binary_lo": rs["kappa_binary"][1],
                    "kappa_binary_hi": rs["kappa_binary"][2],
                }
            )
        kc = tl.kappa_curve(groups, grid, a.nboot, np.random.default_rng(a.seed + 1))
        kc_rows.append(
            pd.DataFrame(
                {
                    "set": setname,
                    "t": kc["t"],
                    "kappa": kc["kappa"],
                    "lo": kc["lo"],
                    "hi": kc["hi"],
                }
            )
        )
    pd.DataFrame(rep_rows).to_csv(a.out / "replicates.csv", index=False)
    pd.concat(kc_rows).to_csv(
        a.out / "replicate_kappa_curve.csv", index=False, float_format="%.5f"
    )
    # k >= 10 usage check on a tier with enough low-k residues
    kt = inp.TIERS[inp.TIERS.index(a.kcheck_tier) :]
    K, _kacc = inp.define_set(
        b, kt, a.exclude_membrane_mimetic, ids, apply_base=not a.no_base_filter
    )
    gk, _ = replicate_groups(b, K, deposited, with_k=True, redep=redep)
    ks, kz, kr = kcheck(b, K, xray, noe, pi0, a.nboot, a.seed + 3, gk)
    allk = np.concatenate([b.K[c][np.isfinite(b.G[c])] for c in b.G])
    setk = np.concatenate([b.K[c][np.isfinite(b.G[c])] for c in S])
    ks["share_k_lt_10"] = {
        "release_all_chains": round(float(np.mean(allk < 10)), 4),
        "analysis_set": round(float(np.mean(setk < 10)), 4),
    }
    ks["tier"] = a.kcheck_tier
    ks["chains"] = len(K)
    pd.DataFrame([{kk: _point(v) for kk, v in r.items()} for r in kz]).to_csv(
        a.out / "kcheck_zone.csv", index=False
    )
    pd.DataFrame(
        [{kk: _point(v) for kk, v in r.items() if kk != "cuts"} for r in kr]
    ).to_csv(a.out / "kcheck_replicates.csv", index=False)
    log(
        "k check:",
        json.dumps({r["k"]: [r["kappa_binary"], r.get("disordered_flip")] for r in kr}),
    )
    return reps, ks


# ----------------------------------------------------------------------------- tables of main
def lr_at_cuts_rows(cal) -> list:
    """Rows of lr_at_cuts.csv: per estimator and published value, the consensus LR, the
    posterior at the stated prevalence and the LR of each reference ([pt, lo, hi] -> columns)."""
    lr_rows = []
    for est in ESTIMATORS:
        for c, v in cal["estimators"][est]["consensus"]["at_paper_values"].items():
            row = {
                "estimator": est,
                "G": c,
                "stated_pi": cal["estimators"][est]["consensus"]["pi"][0],
            }
            row.update(flat("LR", v["LR"]))
            row.update(flat("posterior", v["posterior"]))
            for r, x in v["LR_per_reference"].items():
                row.update(flat(f"LR_{r}", x))
            lr_rows.append(row)
    return lr_rows


def precision_check(a, b, xray, noe, ids) -> tuple[dict, list]:
    """The calibration repeated on --precision-tier and stricter (its own LR and prevalence;
    consensus pool only). Returns (results["precision_check"], its thresholds.csv rows)."""
    ptiers = inp.TIERS[inp.TIERS.index(a.precision_tier) :]
    P, pacc = inp.define_set(
        b,
        ptiers,
        a.exclude_membrane_mimetic,
        ids,
        apply_base=not a.no_base_filter,
    )
    pres, _ = calibrate(
        f"{a.precision_tier}+ (precision check)",
        b,
        P,
        xray,
        noe,
        a.nboot,
        a.seed,
        full=False,
    )
    summary = {
        "tier": a.precision_tier,
        "accounting": pacc,
        **calib_summary(pres),
    }
    return summary, thresholds_table(pres, f"precision_{a.precision_tier}")


def validation_sets(b, S, base_all) -> dict:
    """The chain sets of the transport and zone-share tables: the analysis set (all, fit,
    test), every nested and tier-exclusive tier, all unbound chains and the release splits."""
    split_ids = {
        s: {c for c, x in b.split.items() if x == s}
        for s in ("train", "test_trizod", "test_chezod117")
    }
    return {
        "analysis_set": S,
        "analysis_set_fit": {c for c in S if not b.is_test(c)},
        "analysis_set_test": {c for c in S if b.is_test(c)},
        **{f"tier_{t}+": b.nested(t) for t in inp.TIERS},
        **{f"tier_{t}_only": b.in_tiers((t,)) for t in inp.TIERS[:-1]},
        "all_unbound_chains": base_all,
        **split_ids,
    }


def transport_rows(b, sets, it) -> list:
    """Rows of transport.csv: the prevalence (EM with the calibration's LR, ``it`` = the
    primary estimator's arrays) and the posterior at the published values of every non-empty
    set, then the posterior at each of :data:`FIXED_PREVALENCES`."""
    trans = []
    for nm, ids_ in sets.items():
        if not ids_:
            continue
        H = np.sum([b.hist_g(c) for c in ids_], 0)
        h = np.broadcast_to(H / H.sum(), it["Lb"].shape)
        p = tl.em_prior(it["Lb"], h)
        pc = tl.posterior(it["Lc"], p)
        row = {
            "set": nm,
            "chains": len(ids_),
            "residues": int(H.sum()),
            **flat("pi_em", tl.pt_ci(p, 4)),
        }
        for i, c in enumerate(PAPER):
            row.update(flat(f"posterior_at_{c:.2f}", tl.pt_ci(pc[:, i], 4)))
        trans.append(row)
    for pv in FIXED_PREVALENCES:
        pc = tl.posterior(it["Lc"], np.full(len(it["Lc"]), pv))
        row = {"set": f"fixed prevalence {pv:.2f}", "pi_em": pv}
        for i, c in enumerate(PAPER):
            row.update(flat(f"posterior_at_{c:.2f}", tl.pt_ci(pc[:, i], 4)))
        trans.append(row)
    return trans


def zone_share_rows(b, sets, cuts_est) -> list:
    """Rows of zone_shares.csv: per set with scored residues, the share of residues in each
    zone and above the binary cut, at the published values and at the estimated cuts."""
    zs = []
    for nm, ids_ in sets.items():
        g = b.residues(ids_)
        if not len(g):
            continue
        for lab, cuts in (("paper_values", PAPER), ("estimated_cuts", cuts_est)):
            if any(c is None for c in cuts):
                continue
            zs.append(
                {
                    "set": nm,
                    "cuts_from": lab,
                    "cuts": "/".join(f"{c:.3f}" for c in cuts),
                    "chains": len(ids_),
                    "residues": len(g),
                    "ordered": round(float(np.mean(g < cuts[0])), 5),
                    "indeterminate": round(
                        float(np.mean((g >= cuts[0]) & (g < cuts[2]))), 5
                    ),
                    "disordered": round(float(np.mean(g >= cuts[2])), 5),
                    "binary_disordered": round(float(np.mean(g >= cuts[1])), 5),
                }
            )
    return zs


def g_histogram(b, sets) -> dict:
    """Columns of g_histogram.csv: the scored residues per 0.01 G bin of the analysis set and
    of the unfiltered tier and stricter."""
    gh = {"G_lo": tl.EDGES}
    for nm in ("analysis_set", "tier_unfiltered+"):
        gh[nm] = np.sum([b.hist_g(c) for c in sets[nm]], 0).astype(int)
    return gh


# ----------------------------------------------------------------------------- main
def input_digests(a) -> dict:
    """SHA-256 of every input file (provenance of a run)."""
    d = {
        k: optional_sha256(getattr(a, k))
        for k in ("release", "xray_labels", "xray_chains", "hetnoe_labels", "shifts")
    }
    d.update(
        {
            f"scores_{t}": optional_sha256(a.scored_dir / t / "scores.json")
            for t in inp.TIERS
        }
    )
    d.update({k: optional_sha256(v) for k, v in inp.leakage_files(a.build_dir).items()})
    if getattr(a, "bmrb_dir", None) is not None:
        d["bmrb_snapshot"] = optional_sha256(Path(a.bmrb_dir) / "BMRB_SNAPSHOT.json")
    return d


def resolve_inputs(a) -> None:
    """Fill the inputs this script shares with disprot_tiers.py (flag > environment variable >
    default under the data root): scored_dir, release, xray_labels, xray_chains, hetnoe_labels."""
    root = data_root()
    lab = root / "data" / "interim"
    a.scored_dir = _path(a.scored_dir, "TRIZOD_SCORED_DIR", lab / "scored")
    a.release = _path(
        a.release,
        "TRIZOD_RELEASE_PARQUET",
        root / "data" / "processed" / "trizod_dataset.parquet",
    )
    a.xray_labels = _path(a.xray_labels, "TRIZOD_XRAY_LABELS", root / ri.XRAY_LABELS)
    a.xray_chains = _path(
        a.xray_chains,
        "TRIZOD_XRAY_CHAINS",
        a.xray_labels.parent / "chains_filtered.parquet",
    )
    a.hetnoe_labels = _path(
        a.hetnoe_labels, "TRIZOD_HETNOE_LABELS", root / ri.HETNOE_LABELS
    )


def parse_args(argv=None):
    """The command line (the module docstring is its help), with every input path resolved
    (flag > environment variable > default) and --out required."""
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    ap.add_argument("--scored-dir", help="build scored dir holding <tier>/scores.json")
    ap.add_argument("--release", help="release Parquet of the same build")
    ap.add_argument(
        "--xray-labels",
        help="residues.parquet of xray/01_map_and_label.py (references A, B)",
    )
    ap.add_argument(
        "--xray-chains",
        help="chains_filtered.parquet of the same run (label-time sequences)",
    )
    ap.add_argument(
        "--hetnoe-labels",
        help="noe_residues_primary.parquet of hetnoe/03_select.py (reference C)",
    )
    ap.add_argument(
        "--shifts",
        help="trizod_shifts.parquet of the same release (re-depositions; default: next to --release)",
    )
    ap.add_argument(
        "--build-dir",
        help="build work dir of the same build (final_dataset/, mmseqs/): its leakage step defines "
        "the near-test chains, left out of the fit side of the held-out check "
        "(default: $TRIZOD_THRESHOLD_BUILD_DIR, else <scored-dir>/../build)",
    )
    ap.add_argument(
        "--bmrb-dir",
        help="BMRB snapshot of the same build: the replicate validation reads the deposited pH "
        "and temperature there (default: $TRIZOD_THRESHOLD_BMRB_DIR, else "
        "<scored-dir>/../../raw/bmrb_entries)",
    )
    ap.add_argument("--out", help="output directory")
    ap.add_argument(
        "--replicates-from",
        help="re-run only the replicate validation (and the k check) against the calibration "
        "of this earlier run directory; its other outputs are copied to --out",
    )
    ap.add_argument(
        "--tier",
        default="strict",
        choices=inp.TIERS,
        help="calibrate on this tier and stricter (default strict)",
    )
    ap.add_argument(
        "--precision-tier",
        default="moderate",
        help="tier of the precision check ('none' to skip)",
    )
    ap.add_argument(
        "--kcheck-tier",
        default="moderate",
        help="tier of the k >= 10 usage check (strict has few low-k residues)",
    )
    ap.add_argument(
        "--exclude-membrane-mimetic",
        action="store_true",
        help="also drop chains with a membrane mimetic (the label pipeline's filter; reproduces the "
        "soundness check's 'strict_current' set on the 2026-11-11 build)",
    )
    ap.add_argument(
        "--chain-ids",
        help="restrict the analysis set to these ids: file.json[:key] or a text file",
    )
    ap.add_argument(
        "--no-base-filter",
        action="store_true",
        help="do not apply the unbound/native/solution filter",
    )
    ap.add_argument(
        "--nboot", type=int, default=1000, help="bootstrap replicates (default 1000)"
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=20261116,
        help="RNG seed (default 20261116, the framework's)",
    )
    ap.add_argument(
        "--core-only",
        action="store_true",
        help="calibration only (no precision/k checks, replicates, ...)",
    )
    a = ap.parse_args(argv)
    resolve_inputs(a)
    # not TRIZOD_BUILD_DIR: that one belongs to the paper configuration, whose four build
    # variables go together (scripts/figures/paper/paper_config.py)
    a.build_dir = _path(
        a.build_dir, "TRIZOD_THRESHOLD_BUILD_DIR", a.scored_dir.parent / "build"
    )
    a.bmrb_dir_given = bool(a.bmrb_dir or os.environ.get("TRIZOD_THRESHOLD_BMRB_DIR"))
    a.bmrb_dir = _path(
        a.bmrb_dir,
        "TRIZOD_THRESHOLD_BMRB_DIR",
        a.scored_dir.parent.parent / "raw" / "bmrb_entries",
    )
    a.shifts_given = bool(a.shifts or os.environ.get("TRIZOD_SHIFTS_PARQUET"))
    a.shifts = _path(
        a.shifts, "TRIZOD_SHIFTS_PARQUET", a.release.with_name("trizod_shifts.parquet")
    )
    out = a.out or os.environ.get("TRIZOD_THRESHOLD_FRAMEWORK_DIR")
    if not out:
        ap.error("--out (or $TRIZOD_THRESHOLD_FRAMEWORK_DIR) is required")
    a.out = Path(out).expanduser()
    return a


def replicates_only(a) -> None:
    """--replicates-from: re-run the replicate validation (and the k check that shares its
    replicate groups) of an earlier run against that run's calibration, which replicates never
    enter. Inputs and settings are the earlier run's (stops when an input file changed since);
    its other outputs are copied to --out unchanged."""
    t0 = time.time()
    src = Path(a.replicates_from).expanduser().resolve()
    R = json.loads((src / "results.json").read_text())
    if "k_check" not in R:
        raise SystemExit(
            f"{src} is a --core-only run: it has no replicate validation to re-run"
        )
    st, inn = R["settings"], R["inputs"]
    for k in ("scored_dir", "release", "xray_labels", "xray_chains", "hetnoe_labels"):
        setattr(a, k, Path(inn[k]))
    # only for the input digests (the near-test chains enter no replicate statistic)
    a.build_dir = Path(inn["build_dir"]) if inn.get("build_dir") else None
    # the run's snapshot, unless --bmrb-dir names one (a run without a record read the paper
    # configuration's snapshot: then the default under the run's scored dir)
    if not a.bmrb_dir_given:
        a.bmrb_dir = (
            Path(inn["bmrb_dir"])
            if inn.get("bmrb_dir")
            else a.scored_dir.parent.parent / "raw" / "bmrb_entries"
        )
    if not a.shifts_given:
        a.shifts = (
            Path(inn["shifts"])
            if inn.get("shifts")
            else a.release.with_name("trizod_shifts.parquet")
        )
    a.tier, a.nboot, a.seed = st["tier"], st["nboot"], st["seed"]
    a.exclude_membrane_mimetic, a.chain_ids = (
        st["exclude_membrane_mimetic"],
        st["chain_ids"],
    )
    a.no_base_filter = not st["base_filter"]
    a.kcheck_tier = R["k_check"]["tier"]
    dig = input_digests(a)
    # a --shifts file or --bmrb-dir given here replaces the run's: only the replicates read them
    given = {"shifts": a.shifts_given, "bmrb_snapshot": a.bmrb_dir_given}
    changed = [
        k for k, v in R["input_sha256"].items() if dig.get(k) != v and not given.get(k)
    ]
    if changed:
        raise SystemExit(f"inputs changed since the run in {src}: {changed}")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.out.resolve() != src:
        for f in sorted(src.iterdir()):
            if f.is_file():
                shutil.copy2(f, a.out / f.name)
    log(f"replicate validation re-run from {src} | shifts {a.shifts}")
    b = inp.Build(a.release, a.scored_dir)
    xray, _ = inp.join_xray(b, a.xray_labels, a.xray_chains)
    noe, _ = inp.join_hetnoe(b, a.hetnoe_labels)
    ids = inp.read_ids(a.chain_ids) if a.chain_ids else None
    tiers = inp.TIERS[inp.TIERS.index(a.tier) :]
    S, _ = inp.define_set(
        b, tiers, a.exclude_membrane_mimetic, ids, apply_base=not a.no_base_filter
    )
    base_all, _ = inp.base_filter(b, a.exclude_membrane_mimetic)
    cons = R["calibration"]["estimators"][ESTIMATORS[0]]["consensus"]
    cuts_est = tuple(cons["cuts"][f"{lv:.2f}"]["t"] for lv in LEVELS)
    R["replicates"], R["k_check"] = replicate_validation(
        a,
        b,
        S,
        base_all,
        xray,
        noe,
        ids,
        cuts_est,
        cons["pi"][0],
        redeposits(b, a.shifts),
        deposited_ph_t(b, a.bmrb_dir),
    )
    R["inputs"]["shifts"] = str(a.shifts)
    R["input_sha256"]["shifts"] = dig["shifts"]
    R["inputs"]["bmrb_dir"] = str(a.bmrb_dir)
    R["input_sha256"]["bmrb_snapshot"] = dig["bmrb_snapshot"]
    R["replicates_rerun"] = {
        "from": str(src),
        "what": "replicates, replicate_kappa_curve, k_check (kcheck_zone, kcheck_replicates); "
        "everything else copied from the earlier run",
        "runtime_s": round(time.time() - t0, 1),
    }
    (a.out / "results.json").write_text(json.dumps(clean(R), indent=1, allow_nan=False))
    log(
        "replicates:",
        json.dumps(
            {
                k: [
                    R["replicates"][k]["n_pairs"],
                    R["replicates"][k]["paper_values"]["kappa_binary"],
                ]
                for k in ("analysis_set", "all_unbound_chains")
            }
        ),
    )
    log(
        f"replicate validation done in {R['replicates_rerun']['runtime_s']} s -> {a.out}"
    )
    prev = (src / "log.txt").read_text() if (src / "log.txt").is_file() else ""
    (a.out / "log.txt").write_text(prev + "\n".join(LOG) + "\n")


def main(argv=None) -> None:
    """Calibrate the cuts on the analysis set and, unless --core-only, run the precision,
    held-out, replicate, transport and zone-share checks; write every output to --out."""
    a = parse_args(argv)
    if a.replicates_from:
        replicates_only(a)
        return
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    log(
        f"inputs: scored {a.scored_dir} | release {a.release} | xray {a.xray_labels} | hetnoe {a.hetnoe_labels}"
        f" | build {a.build_dir} | snapshot {a.bmrb_dir}"
    )
    b = inp.Build(a.release, a.scored_dir)
    log("tiers:", json.dumps(b.tier_check))
    near = b.set_near_test(a.build_dir)
    log("near-test chains (fit, not in the held-out comparison):", json.dumps(near))
    # the replicate validation's inputs, read before the calibration: a missing snapshot or
    # shift table stops the run here, not after the bootstraps
    if not a.core_only:
        deposited = deposited_ph_t(b, a.bmrb_dir)
        redep = redeposits(b, a.shifts)
    xray, jx = inp.join_xray(b, a.xray_labels, a.xray_chains)
    noe, jn = inp.join_hetnoe(b, a.hetnoe_labels)
    ids = inp.read_ids(a.chain_ids) if a.chain_ids else None
    tiers = inp.TIERS[inp.TIERS.index(a.tier) :]
    S, acc = inp.define_set(
        b, tiers, a.exclude_membrane_mimetic, ids, apply_base=not a.no_base_filter
    )
    log("analysis set:", json.dumps(acc[-1]))
    R = {
        "protocol": __doc__,
        "settings": {
            "paper_values": PAPER,
            "levels": LEVELS,
            "sensitivity_levels": SENS_LEVELS,
            "pools": POOLS,
            "estimators": ESTIMATORS,
            "primary_estimator": ESTIMATORS[0],
            "nboot": a.nboot,
            "seed": a.seed,
            "hetnoe_cut": 0.5,
            "hetnoe_field_aware": f"< 0.5 up to {inp.FIELD_SPLIT_MHZ:g} MHz, < 0.6 above "
            "(nominal 600 MHz instruments count as 600 MHz)",
            "fit_chains": "analysis-set chains not in a test split",
            "heldout_fit_side": "fit chains without the near-test chains (Build.set_near_test)",
            "evidence_odds": EVIDENCE,
            "tier": a.tier,
            "analysis_tiers": tiers,
            "exclude_membrane_mimetic": a.exclude_membrane_mimetic,
            "base_filter": not a.no_base_filter,
            "chain_ids": a.chain_ids,
            "rule": "disordered iff G >= t",
        },
        "inputs": {
            k: None if getattr(a, k) is None else str(getattr(a, k))
            for k in (
                "scored_dir",
                "release",
                "xray_labels",
                "xray_chains",
                "hetnoe_labels",
                "shifts",
                "build_dir",
                "bmrb_dir",
            )
        },
        "input_sha256": input_digests(a),
        "near_test": near,
        "tiers": b.tier_check,
        "join": {"xray": jx, "hetnoe": jn},
        "analysis_set": {
            "accounting": acc,
            "chains": len(S),
            "fit_chains": sum(1 for c in S if not b.is_test(c)),
            "test_chains": sum(1 for c in S if b.is_test(c)),
            "fit_chains_near_test": sum(1 for c in S if c in b.near_test),
        },
    }
    pd.DataFrame(acc).to_csv(a.out / "set_accounting.csv", index=False)
    cal, arrays = calibrate(f"{a.tier}+", b, S, xray, noe, a.nboot, a.seed, full=True)
    R["calibration"] = cal
    curves_tables(arrays, a.out)
    trows = thresholds_table(cal, "calibration")
    est0 = ESTIMATORS[0]
    pi0 = cal["estimators"][est0]["consensus"]["pi"][0]
    cuts_est = tuple(
        cal["estimators"][est0]["consensus"]["cuts"][f"{lv:.2f}"]["t"] for lv in LEVELS
    )
    # LR / posterior at the published values, per estimator (prevalence-free LR; posterior at stated pi)
    pd.DataFrame(lr_at_cuts_rows(cal)).to_csv(a.out / "lr_at_cuts.csv", index=False)

    if not a.core_only:
        # precision check on a looser tier (its own LR and prevalence)
        if a.precision_tier != "none":
            R["precision_check"], precision_rows = precision_check(a, b, xray, noe, ids)
            trows += precision_rows
        base_all, _ = inp.base_filter(b, a.exclude_membrane_mimetic)
        # held-out test chains (published zones and binary cut)
        R["heldout"] = heldout(
            b, S, xray, noe, PAPER, pi0, a.nboot, np.random.default_rng(a.seed + 2)
        )
        # replicate agreement (same conditions) and the k >= 10 usage check
        R["replicates"], R["k_check"] = replicate_validation(
            a,
            b,
            S,
            base_all,
            xray,
            noe,
            ids,
            cuts_est,
            pi0,
            redep,
            deposited,
        )
        # sets for transport and zone shares
        sets = validation_sets(b, S, base_all)
        R["transport"] = trans = transport_rows(b, sets, arrays[est0])
        pd.DataFrame(trans).to_csv(a.out / "transport.csv", index=False)
        R["zone_shares"] = zs = zone_share_rows(b, sets, cuts_est)
        pd.DataFrame(zs).to_csv(a.out / "zone_shares.csv", index=False)
        pd.DataFrame(g_histogram(b, sets)).to_csv(
            a.out / "g_histogram.csv", index=False
        )
        # hetNOE vs G (all joined residues; analysis-set fit residues)
        rng = np.random.default_rng(a.seed + 4)
        fit_ids = sets["analysis_set_fit"]
        R["hetnoe_spearman"] = {
            "all_joined": spearman_boot(noe, a.nboot, rng),
            "analysis_set_fit": spearman_boot(noe[noe.id.isin(fit_ids)], a.nboot, rng),
        }
    pd.DataFrame(trows).to_csv(a.out / "thresholds.csv", index=False)
    R["runtime_s"] = round(time.time() - t0, 1)
    (a.out / "results.json").write_text(json.dumps(clean(R), indent=1, allow_nan=False))
    pc = cal["paper_check"][est0]
    log(
        "paper values:",
        json.dumps(
            {
                k: [v["paper_value"], v["estimate"], v["CI"], v["inside_CI"]]
                for k, v in pc.items()
            }
        ),
    )
    log(f"done in {R['runtime_s']} s -> {a.out}")
    (a.out / "log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
