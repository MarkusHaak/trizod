"""TriZOD labels against DisProt per quality tier: ROC AUC of the per-residue G-score (and of the
CheZOD-style Z-score) against reference A of the threshold framework, DisProt 2026_06 disorder regions
(positive) against residues resolved in X-ray structures outside them (negative), for each nested tier
(unfiltered+, tolerant+, moderate+, strict).

Reuses the framework (framework/inputs.py, framework/thrlib.py), nothing re-implemented for reference A:
  Build            release G / k / split / cluster keys; score tier = strictest tier holding the chain
  join_xray        reference labels re-joined to the build by chain id and sequence (G, k from the build)
  define_set       chains of the tier and stricter (= Build.nested(tier)) within the base filter:
                   unbound, not denatured/unfolded, no cosolvent evidence, solution, n_scored > 0,
                   not in trizod/dataset/data/excluded_chains.tsv
  components, Boot reference histograms per sequence cluster and the joint cluster bootstrap over A, B,
                   C and the prior chains (seed 20261116, 1,000 replicates), so the strict row equals the
                   framework's AUC of reference A (Supplementary Fig. 20; numbers_threshold aucThrRefA)
  auc_hist         ROC AUC from class counts in 0.01 bins of G (ties within a bin count one half)

Test splits (test_trizod, test_chezod117) are held out of the primary rows, as in the framework fit:
the strict row then reproduces the framework, the test sets stay untouched by every analysis that is
not the held-out check, and each nested tier adds only the non-test chains of the looser tiers (the
TriZOD test set is drawn from the strict pool, so its chains would enter every tier alike).
Sensitivity rows: all chains (fit + test) and test chains only; on this build they move the AUC by
at most 0.002. The fit rows keep the non-test chains the release kept out of training as similar to a
test chain (as the framework fit), so the test-only rows are not independent of them; the framework's
held-out check (compute.heldout) leaves those chains out.
The labels (xray/01_map_and_label.py) never cover membrane-mimetic chains (its chain filter).

Z: the released per-residue zscores (higher = more ordered, so -Z is the disorder score). G and Z AUCs
are computed on the same residues with the same bootstrap multiplicities (exact ranks: one group per
distinct score), so their difference has a paired interval; the G AUC on 0.01 bins (the framework's
estimator) is the primary G value.

Also: tier-exclusive sets (chains whose strictest tier is exactly the tier), paired differences of each
nested tier against strict (one bootstrap over the clusters of unfiltered+, applied to every subset),
the AUC by shift count k (< 10, >= 10), binary-call metrics at G >= 0.35, and the AUC of references B
and C on the same chain sets (context).

Inputs (flag > environment variable > framework default, compute.resolve_inputs):
  --scored-dir $TRIZOD_SCORED_DIR, --release $TRIZOD_RELEASE_PARQUET, --xray-labels $TRIZOD_XRAY_LABELS,
  --xray-chains $TRIZOD_XRAY_CHAINS, --hetnoe-labels $TRIZOD_HETNOE_LABELS, --out (required)
Outputs (in --out): results.json, auc_by_tier.csv, auc_diff_vs_strict.csv, set_accounting.csv,
roc_curves.csv, log.txt.

Run:
  source <build>/scripts/env_<date>.sh   # e.g. env_2026-12-03b.sh of the build of record
  uv run --extra figures --with pyarrow python scripts/validation/threshold_calibration/disprot_tiers.py \
      --scored-dir $RB/root/data/interim/scored --release $RB/release/trizod_dataset.parquet \
      --out $T/data/interim/disprot-tiers-2026-12-03b
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "framework"))
import compute as cp
import inputs as inp
import thrlib as tl

BIN_CUT = 0.35  # the binary call (disordered iff G >= 0.35)
K_SPLIT = 10  # the k >= 10 note
# a k stratum gets its own AUC only with this many residues of each class
MIN_CLASS_RESIDUES = 20
LOG: list[str] = []


def log(*a) -> None:
    """Print the arguments as one line and keep it for log.txt."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------- helpers
def load_z(b: inp.Build, release: Path) -> dict:
    """Per-chain Z arrays from the release, NaN where the build's G is unscored (the same mask)."""
    rel = pd.read_parquet(release, columns=["id", "zscores"])
    out = {}
    for cid, z in zip(rel.id, rel.zscores):
        z = np.asarray(z, float)
        out[cid] = np.where(np.isfinite(b.G[cid]), z, np.nan)
    return out


def ref_a(b: inp.Build, xray: pd.DataFrame, chains: set, which: str) -> pd.DataFrame:
    """Reference-A residues of `chains`; the selection of inputs.components (fit = non-test, test =
    test-split chains) plus 'all'."""
    d = xray[xray.set == "A"]
    m = np.array(d.id.isin(chains).to_numpy(), dtype=bool)
    test = d.id.map(b.split).isin(inp.TEST).to_numpy()
    if which == "fit":
        m &= ~test
    elif which == "test":
        m &= test
    return d[m]


def auc_exact(score, y, col, W) -> np.ndarray:
    """ROC AUC of `score` (higher = disordered) per row of the cluster multiplicities W (rows x
    clusters; `col` maps residues to W's columns); one group per distinct score, ties count one half."""
    score = np.asarray(score, float)
    assert np.isfinite(score).all()
    o = np.argsort(score, kind="stable")
    s, yy, cc = score[o], np.asarray(y, float)[o], np.asarray(col)[o]
    starts = np.r_[0, np.flatnonzero(np.diff(s) > 0) + 1]
    out = np.empty(len(W))
    for i in range(0, len(W), 64):
        w = W[i : i + 64][:, cc]
        hp = np.add.reduceat(w * yy, starts, axis=1)
        hn = np.add.reduceat(w * (1 - yy), starts, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[i : i + 64] = tl.auc_hist(hp, hn)
    return out


def binary_metrics(Hp: np.ndarray, Hn: np.ndarray, cut: float) -> dict:
    """Residue-level calls G >= cut against the reference, per bootstrap row."""
    P, N = Hp.sum(1), Hn.sum(1)
    tp, fp, fn, tn = tl.binary_counts(Hp, Hn, P, N, cut)
    mcc = tl.mcc(tp, fp, fn, tn)
    return {
        "accuracy": tl.pt_ci((tp + tn) / (P + N), 4),
        "balanced_accuracy": tl.pt_ci(0.5 * (tp / P + tn / N), 4),
        "TPR": tl.pt_ci(tp / P, 4),
        "TNR": tl.pt_ci(tn / N, 4),
        "MCC": tl.pt_ci(mcc, 4),
    }


def attach_z(d: pd.DataFrame, Z: dict) -> np.ndarray:
    """The released Z of each residue of ``d`` (columns id, idx); every one must be finite."""
    z = np.array([Z[c][i] for c, i in zip(d.id, d.idx)], float)
    assert np.isfinite(z).all(), "Z missing where G is scored"
    return z


# ----------------------------------------------------------------------------- one set
def evaluate(name, kind, b, S, xray, noe, Z, which, nboot, seed) -> tuple[dict, dict]:
    """AUC of G and Z against reference A on the `which` chains of set S. fit / test: the framework's
    components + joint Boot; all: an independent cluster bootstrap of the A clusters (heldout-style).
    Returns (row, extras for paired / ROC use)."""
    dA = ref_a(b, xray, S, which).reset_index(drop=True)
    row = {
        "set": name,
        "kind": kind,
        "chains_in": which,
        "set_chains": len(S),
        "set_chains_in": sum(
            1 for c in S if (which == "all") or ((b.is_test(c)) == (which == "test"))
        ),
        "A_chains": int(dA.id.nunique()),
        "A_residues": len(dA),
        "A_positives": int(dA.y.sum()),
        "A_negatives": int((dA.y == 0).sum()),
        "A_uniprot_accessions": int(dA.acc.nunique()),
        "A_share_k_lt_10": round(float(np.mean(dA.k < K_SPLIT)), 4)
        if len(dA)
        else None,
        "A_chains_by_split": dA.drop_duplicates("id")
        .id.map(b.split)
        .value_counts()
        .to_dict(),
    }
    if dA.y.sum() == 0 or (dA.y == 0).sum() == 0:
        log(f"[{name} | {which}] skipped: one class empty")
        return row, {}
    uk, pos, neg = inp.cluster_hist(
        dA.ckey.to_numpy(), dA.G.to_numpy(), dA.y.to_numpy()
    )
    if which in ("fit", "test"):
        comps, meta = inp.components(b, S, xray, noe, which)
        # the residues selected here are exactly the framework's reference-A histogram
        assert list(uk) == list(comps["A"][0])
        assert np.array_equal(pos, comps["A"][1]) and np.array_equal(neg, comps["A"][2])
        boot = tl.Boot(comps, nboot, seed, curves=False)
        W, Hp, Hn = boot.W["A"], boot.Hp["A"], boot.Hn["A"]
        row["bootstrap"] = (
            "joint cluster bootstrap over A, B, C and the prior chains (framework Boot)"
        )
        for r in ("B", "C"):
            row[f"{r}_chains"] = meta[r]["chains"]
            row[f"{r}_residues"] = meta[r]["residues"]
            row[f"{r}_positives"] = meta[r]["positives"]
            with np.errstate(invalid="ignore", divide="ignore"):
                row[f"AUC_{r}_G"] = tl.pt_ci(tl.auc_hist(boot.Hp[r], boot.Hn[r]), 4)
    else:
        W = tl.boot_weights(len(uk), nboot, np.random.default_rng(seed))
        Hp, Hn = W @ pos, W @ neg
        row["bootstrap"] = "cluster bootstrap of the reference-A clusters (independent)"
    row["A_clusters"] = len(uk)
    col = np.searchsorted(np.asarray(uk), dA.ckey.astype(str).to_numpy())
    z = attach_z(dA, Z)
    y = dA.y.to_numpy()
    g_bin = tl.auc_hist(Hp, Hn)
    g_ex = auc_exact(dA.G.to_numpy(), y, col, W)
    z_ex = auc_exact(-z, y, col, W)
    row["AUC_G"] = tl.pt_ci(g_bin, 4)
    row["AUC_G_exact"] = tl.pt_ci(g_ex, 4)
    row["AUC_Z"] = tl.pt_ci(z_ex, 4)
    row["AUC_G_minus_Z"] = tl.pt_ci(g_ex - z_ex, 4)
    for lab, m in (
        ("k_lt_10", dA.k.to_numpy() < K_SPLIT),
        ("k_ge_10", dA.k.to_numpy() >= K_SPLIT),
    ):
        if y[m].sum() >= MIN_CLASS_RESIDUES and (1 - y[m]).sum() >= MIN_CLASS_RESIDUES:
            ge = auc_exact(dA.G.to_numpy()[m], y[m], col[m], W)
            ze = auc_exact(-z[m], y[m], col[m], W)
            row[f"{lab}_residues"] = int(m.sum())
            row[f"AUC_G_{lab}"] = tl.pt_ci(ge, 4)
            row[f"AUC_Z_{lab}"] = tl.pt_ci(ze, 4)
            row[f"AUC_G_minus_Z_{lab}"] = tl.pt_ci(ge - ze, 4)
    row[f"binary_G_ge_{BIN_CUT}"] = binary_metrics(Hp, Hn, BIN_CUT)
    log(
        f"[{name} | {which}] chains {row['A_chains']} clusters {len(uk)} residues {row['A_residues']} "
        f"(+{row['A_positives']} / -{row['A_negatives']}) | AUC G {row['AUC_G']} exact "
        f"{row['AUC_G_exact']} | Z {row['AUC_Z']} | G-Z {row['AUC_G_minus_Z']}"
    )
    return row, {"dA": dA, "z": z, "pos": pos, "neg": neg}


# ----------------------------------------------------------------------------- main
def parse_args(argv=None):
    """The command line; inputs not given take the framework's defaults
    (``compute.resolve_inputs``)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scored-dir")
    ap.add_argument("--release")
    ap.add_argument("--xray-labels")
    ap.add_argument("--xray-chains")
    ap.add_argument("--hetnoe-labels")
    ap.add_argument("--out", required=True)
    ap.add_argument("--nboot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261116)
    a = ap.parse_args(argv)
    cp.resolve_inputs(a)  # the framework's defaults
    a.out = Path(a.out).expanduser()
    return a


def flat_row(r: dict) -> dict:
    """One row of auc_by_tier.csv: [pt, lo, hi] values as three columns, the binary-call
    metrics as ``<metric>_at_<cut>`` columns, other dicts as JSON."""
    out = {}
    for k, v in r.items():
        if isinstance(v, dict) and k.startswith("binary"):
            for m, x in v.items():
                out.update(cp.flat(f"{m}_at_{BIN_CUT}", x))
        elif isinstance(v, dict):
            out[k] = json.dumps(v)
        else:
            out.update(cp.flat(k, v))
    return out


def label_universe(b: inp.Build, xray_chains) -> dict:
    """Chain counts of the base filter, with and without membrane mimetics, and how many of
    them the label pipeline never saw (``xray_chains``: its chains_filtered.parquet)."""
    seen = set(pd.read_parquet(xray_chains, columns=["id"]).id)
    base_nm, _ = inp.base_filter(b, exclude_membrane=True)
    base_all, _ = inp.base_filter(b, exclude_membrane=False)
    return {
        "base_filter_chains": len(base_all),
        "base_filter_chains_without_membrane_mimetic": len(base_nm),
        "of_these_absent_from_label_pipeline": len(base_nm - seen),
        "membrane_mimetic_chains_in_base_filter (never labelled)": len(
            base_all - base_nm
        ),
    }


def paired_vs_strict(extras: dict, nboot: int, seed: int) -> list:
    """Rows of auc_diff_vs_strict.csv: the exact AUC of G and Z of every nested set (fit
    chains; ``extras`` of :func:`evaluate`) and its difference to strict, all on one bootstrap
    of the reference-A clusters of unfiltered+ (seed ``seed + 5``)."""
    dU = extras["unfiltered+"][1]["dA"]
    uk = np.unique(dU.ckey.astype(str).to_numpy())
    Wu = tl.boot_weights(len(uk), nboot, np.random.default_rng(seed + 5))
    paired = {}
    for name, (_S, ex) in extras.items():
        d = ex["dA"]
        col = np.searchsorted(uk, d.ckey.astype(str).to_numpy())
        assert np.array_equal(uk[col], d.ckey.astype(str).to_numpy())
        y = d.y.to_numpy()
        paired[name] = {
            "G": auc_exact(d.G.to_numpy(), y, col, Wu),
            "Z": auc_exact(-ex["z"], y, col, Wu),
        }
    drows = []
    for name in extras:
        for sc in ("G", "Z"):
            drows.append(
                {
                    "set": name,
                    "score": sc,
                    **cp.flat("AUC_shared_boot", tl.pt_ci(paired[name][sc], 4)),
                    **cp.flat(
                        "minus_strict",
                        tl.pt_ci(paired[name][sc] - paired["strict"][sc], 4),
                    ),
                }
            )
    return drows


def roc_rows(extras: dict) -> list:
    """Rows of roc_curves.csv (full data, fit chains of every nested set): G on its 0.01
    bins, Z on 0.1 steps (disordered iff Z <= t)."""
    roc = []
    for name, (_S, ex) in extras.items():
        hp, hn = ex["pos"].sum(0), ex["neg"].sum(0)
        P, N = hp.sum(), hn.sum()
        for j in range(tl.NB + 1):
            roc.append(
                {"set": name, "score": "G", "threshold": j / tl.NB,
                 "TPR": hp[j:].sum() / P, "FPR": hn[j:].sum() / N}
            )  # fmt: skip
        z, y = ex["z"], ex["dA"].y.to_numpy()
        for t in np.round(np.arange(np.floor(z.min()), np.ceil(z.max()) + 0.1, 0.1), 1):
            dis = z <= t  # disordered iff Z <= t
            roc.append(
                {"set": name, "score": "Z", "threshold": t,
                 "TPR": (dis & (y == 1)).sum() / (y == 1).sum(),
                 "FPR": (dis & (y == 0)).sum() / (y == 0).sum()}
            )  # fmt: skip
    return roc


def main(argv=None) -> None:
    """Evaluate every nested and tier-exclusive set, then write the tables and results.json."""
    a = parse_args(argv)
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    log(
        f"inputs: scored {a.scored_dir} | release {a.release} | xray {a.xray_labels} | hetnoe {a.hetnoe_labels}"
    )
    b = inp.Build(a.release, a.scored_dir)
    log("tiers:", json.dumps(b.tier_check))
    xray, jx = inp.join_xray(b, a.xray_labels, a.xray_chains)
    noe, jn = inp.join_hetnoe(b, a.hetnoe_labels)
    Z = load_z(b, a.release)
    # the UniProt accession (= DisProt entry for reference A) of each labelled residue
    accs = pd.read_parquet(a.xray_labels, columns=["id", "set", "idx", "acc"])
    xray = xray.merge(accs, on=["id", "set", "idx"], how="left", validate="one_to_one")

    # label universe: chains the label pipeline saw (its chain filter also drops membrane mimetics)
    universe = label_universe(b, a.xray_chains)
    log("label universe:", json.dumps(universe))

    rows, acc_rows, extras = [], [], {}
    tiers = inp.TIERS
    for i, t in enumerate(tiers):
        S, acc = inp.define_set(b, tiers[i:], False, None, apply_base=True)
        assert b.nested(t) >= S
        name = f"{t}+" if t != "strict" else "strict"
        acc_rows += [{"set": name, **x} for x in acc]
        for which in ("fit", "all", "test"):
            r, ex = evaluate(name, "nested", b, S, xray, noe, Z, which, a.nboot, a.seed)
            rows.append(r)
            if which == "fit":
                extras[name] = (S, ex)
    for t in tiers[:-1]:
        S, acc = inp.define_set(b, (t,), False, None, apply_base=True)
        name = f"{t}_only"
        acc_rows += [{"set": name, **x} for x in acc]
        r, _ = evaluate(name, "exclusive", b, S, xray, noe, Z, "fit", a.nboot, a.seed)
        rows.append(r)

    # paired differences of the nested tiers against strict: one bootstrap over the A clusters of
    # unfiltered+ (fit), applied to every nested subset
    drows = paired_vs_strict(extras, a.nboot, a.seed)
    log("paired differences vs strict:", json.dumps(drows))

    # ROC curves (full data, fit chains): G on 0.01 bins, Z on 0.1 bins
    pd.DataFrame(roc_rows(extras)).to_csv(
        a.out / "roc_curves.csv", index=False, float_format="%.6g"
    )

    pd.DataFrame([flat_row(r) for r in rows]).to_csv(
        a.out / "auc_by_tier.csv", index=False
    )
    pd.DataFrame(drows).to_csv(a.out / "auc_diff_vs_strict.csv", index=False)
    pd.DataFrame(acc_rows).to_csv(a.out / "set_accounting.csv", index=False)
    R = {
        "protocol": __doc__,
        "settings": {
            "nboot": a.nboot,
            "seed": a.seed,
            "paired_seed": a.seed + 5,
            "binary_cut": BIN_CUT,
            "k_split": K_SPLIT,
            "base_filter": "framework base_filter (exclude_membrane False; labels have none)",
            "reference": "A: DisProt 2026_06 disorder regions vs X-ray-resolved residues outside them",
        },
        "inputs": {
            k: str(getattr(a, k))
            for k in (
                "scored_dir",
                "release",
                "xray_labels",
                "xray_chains",
                "hetnoe_labels",
            )
        },
        "input_sha256": {
            **{
                k: cp.optional_sha256(getattr(a, k))
                for k in ("release", "xray_labels", "xray_chains", "hetnoe_labels")
            },
            **{
                f"scores_{t}": cp.optional_sha256(a.scored_dir / t / "scores.json")
                for t in tiers
            },
        },
        "tiers": b.tier_check,
        "join": {"xray": jx, "hetnoe": jn},
        "label_universe": universe,
        "rows": rows,
        "paired_vs_strict": drows,
        "runtime_s": round(time.time() - t0, 1),
    }
    (a.out / "results.json").write_text(
        json.dumps(cp.clean(R), indent=1, allow_nan=False)
    )
    log(f"done in {R['runtime_s']} s -> {a.out}")
    (a.out / "log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
