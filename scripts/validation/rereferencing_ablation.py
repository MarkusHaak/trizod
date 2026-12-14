"""Re-referencing ablation: does re-referencing make replicate labels agree better?

The unfiltered tier of the release is re-scored with ``--rereference-mode`` none, potenci-only
and lacs (same inputs and arguments as the release run, ``paper_config.RECORD_NAME``); "both" is the
release's own unfiltered ``scores.json`` (a re-run of "both" on a subset reproduced it record
for record, ``<ablation>/subset_check/check_result.json``). The labels of each mode are then
compared between replicate chains, with the paper's definitions (``scripts/figures/paper/
fig3_replicates.py``, nothing re-implemented):

* pairs -- primary: the same-condition replicate pairs of Fig. 4a (``condition_pairs``:
  non-bound chains of identical sequence from different entries, re-depositions dropped
  (``redeposition_pairs``), pH and temperature deposited by both chains, |dpH| <= 0.2 and
  |dT| <= 2 K, seeded order ``SEED + 1``, <= 20 pairs per sequence, >= 10 co-scored residues).
  Secondary: all replicate pairs of the unfiltered tier (``pair_table``, the pairs of
  \\rRepFigUnfiltered and Fig. 4b: seed ``SEED``, <= 20 per sequence).
  The pairs are drawn once, from the release labels, exactly as the paper draws them.
* one fixed set of residue pairs for all four modes: a pair is kept when both chains are
  scored in every mode, and only residues co-scored in every mode count (>= 10, else the pair
  drops). What drops is reported (``pair_accounting.csv``).
* statistic -- the pooled residue-level Pearson r of G between replicates (``pooled``), with
  the paper's 95 % interval: 1,000 bootstrap resamples of sequences, ``numpy`` seed 0
  (``boot_pooled``; checked to give identical intervals). Also the pooled mean |dG| (MAE),
  the flip rate at G = G_DIS and the median per-pair mean |dG| (the Fig. 4a measure,
  ``weighted_median`` with unit weights).
* paired differences between modes: every bootstrap resample is applied to all modes at once,
  so a difference gets a paired percentile interval (and the share of resamples <= 0).
* large-offset split: a pair is "large-offset" when either chain carries a release LACS
  offset of at least ``LARGE_PPM`` ppm on any atom type (|lacs_off_<A>_ppm|, the
  same value in modes lacs and both). Each subset gets its own bootstrap (the paper's method
  on that subset); the difference of an effect between the subsets (large minus rest) comes
  from one joint bootstrap over the sequences of the whole set. Other flag definitions are a
  sensitivity table.
* post hoc (added after the pre-specified split above had been seen): the large-offset pairs
  split by nucleus, a 13C LACS offset >= 1 ppm (C, CA or CB) in either chain ("c13") or a
  15N one only ("n_only"; no 1H LACS offset reaches 1 ppm), each with its own bootstrap, and
  c13 against the pairs below 1 ppm (joint bootstrap). 1 ppm is about 5 POTENCI sigma for
  13C but 2 for 15N.
* context: how far each mode moves the labels of all chains against the release.

The run behind the paper (``data/interim/rereferencing-ablation-2026-12-03b``,
3 December 2026, code commit 1391b73; its ``results.json`` lists every input):
the pairs were drawn from the chain tables and tier labels of release 0.4.2
(its two Parquets and the scores of its bundle, ``rebuild-2026-11-24``
``trizod-dataset-2026-11``), so they differ slightly from the pairs of Fig. 4a
on 0.4.3. The modes are scores of the 0.4.3 build: "both" is the unfiltered
``scores.json`` of ``rebuild-2026-12-03b``, and the other three re-score its
snapshot (``scripts/run_scoring.sh`` of the run folder).

Inputs: ``--ablation`` (``<dir>/scored/<mode>/scores.json``; default
``$TRIZOD_REREF_ABLATION`` or ``<checkout>/data/<paper_config.RECORD_ABLATION>``),
``--both`` (default: the release bundle's ``scores/unfiltered/scores.json``), and the build
that ``paper_config`` resolves (source the build's ``env_<date>.sh`` first).
Outputs (in ``--out``, default the ablation folder): results.json, chain_accounting.csv,
pair_accounting.csv, agreement_by_mode.csv, paired_differences.csv, offset_interaction.csv,
offset_split_sensitivity.csv, label_shift_vs_release.csv, pairs_fixed.csv, log.txt.

Run (code checkout; the scoring runs are ``<ablation>/scripts/run_scoring.sh``):
  source <build>/scripts/env_<date>.sh   # e.g. env_2026-12-03b.sh of the build of record
  uv run --extra figures --with pyarrow python scripts/validation/rereferencing_ablation.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from trizod.offsets import lacs_off_ppm_col, total_off_ppm_col

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures" / "paper"))
import fig3_replicates as fr
import paper_config as pc
import style_paper as sp

from trizod.provenance import file_sha256

MODES = ["none", "potenci-only", "lacs", "both"]  # "both" = the release
CONTRASTS = [
    ("both", "none"),
    ("lacs", "none"),
    ("potenci-only", "none"),
    ("both", "potenci-only"),
    ("both", "lacs"),
]
METRICS = ["r", "mae", "flip", "median_absdg"]
ATOMS = sp.BACKBONE_ATOMS
LARGE_PPM = 1.0  # primary large-offset flag: |LACS offset| >= 1 ppm on any atom type
# sensitivity: (name, description, chain-level or pair-level rule)
C13 = ("C", "CA", "CB")
SENSITIVITY = [
    ("lacs_any_ge_0.5", "either chain: |LACS offset| >= 0.5 ppm, any atom type"),
    ("lacs_any_ge_1", "either chain: |LACS offset| >= 1 ppm, any atom type (primary)"),
    ("lacs_any_ge_2", "either chain: |LACS offset| >= 2 ppm, any atom type"),
    ("lacs_13c_ge_1", "either chain: |LACS offset| >= 1 ppm on C, CA or CB"),
    ("lacs_n_ge_1", "either chain: |LACS offset| >= 1 ppm on N"),
    (
        "lacs_pairdiff_ge_1",
        "the chains' LACS offsets differ by >= 1 ppm on some atom type",
    ),
    ("total_any_ge_1", "either chain: |total applied offset| >= 1 ppm, any atom type"),
]
PAIR_SETS = {
    "same_condition": "same-condition replicate pairs (fig3_replicates.condition_pairs, cond == same; Fig. 4a)",
    "all_replicates": "all replicate pairs of the unfiltered tier (fig3_replicates.pair_table; Fig. 4b, rRepFigUnfiltered)",
}
DEFAULT_ABLATION = pc.CHECKOUT / "data" / pc.RECORD_ABLATION
LOG: list[str] = []


def log(*a) -> None:
    """Print the arguments as one line and keep it for log.txt."""
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def clean(o):
    """JSON-safe copy: numpy to Python, NaN/inf to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


# ------------------------------------------------------------------------------ inputs
def load_scores(path: Path, offsets: bool = False) -> tuple[dict, dict]:
    """``{ID: G array}`` and (with ``offsets``) ``{ID: {lacs_<A>, total_<A>}}`` in ppm."""
    G, off = {}, {}
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            G[r["ID"]] = sp.arr(r["gscores"])
            if offsets:
                off[r["ID"]] = {
                    **{
                        f"lacs_{a}": abs(r.get(lacs_off_ppm_col(a)) or 0.0)
                        for a in ATOMS
                    },
                    **{
                        f"lacs_signed_{a}": r.get(lacs_off_ppm_col(a)) or 0.0
                        for a in ATOMS
                    },
                    **{
                        f"total_{a}": abs(r.get(total_off_ppm_col(a)) or 0.0)
                        for a in ATOMS
                    },
                }
    return G, off


def scoring_runs(ablation: Path) -> dict:
    """Commands and wall times of the scoring runs (``logs/run_scoring.log``)."""
    p = ablation / "logs" / "run_scoring.log"
    out = {"script": str(ablation / "scripts" / "run_scoring.sh")}
    if not p.is_file():
        return out
    txt = p.read_text()
    out["code"] = txt.splitlines()[0] if txt else None
    out["wall_seconds"] = {
        m: int(s)
        for m, s in re.findall(
            r"== (\S+(?:, subset check)?) \([0-9:]+\)\n\s+done in (\d+) s", txt
        )
    }
    return out


def git_state() -> dict:
    """Commit, branch and local changes of the code checkout (``trizod/`` and this script)."""

    def run(*a):
        return subprocess.run(
            ["git", *a], cwd=sp.REPO, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "trizod_modified": run("status", "--short", "--", "trizod").splitlines(),
        "this_script_status": run(
            "status", "--short", "--", str(Path(__file__).resolve())
        ),
    }


# ------------------------------------------------------------------------------ pairs
def paper_pairs(D: fr.Data) -> dict[str, pd.DataFrame]:
    """The paper's pair sets, drawn from the release labels as the paper draws them."""
    C = fr.condition_pairs(D)
    P = fr.pair_table(D)
    return {
        "same_condition": C[C["cond"] == "same"].reset_index(drop=True),
        "all_replicates": P[P["tier"] == "unfiltered"].reset_index(drop=True),
    }


def fix_pairs(P: pd.DataFrame, G: dict, off: dict) -> tuple[pd.DataFrame, dict]:
    """One fixed set of residue pairs for all modes: per pair, the residues co-scored in every
    mode, with the per-mode sufficient statistics (columns ``<mode>|<stat>``)."""
    rows, acc = [], {"n_paper_pairs": len(P), "n_paper_sequences": int(P["sequence"].nunique()),
                     "dropped_chain_missing": 0, "dropped_lt_min_residues": 0,
                     "residues_paper": int(P["n"].sum()), "residues_fixed": 0}  # fmt: skip
    missing = dict.fromkeys(MODES, 0)
    for p in P.itertuples(index=False):
        if any(p.a not in G[m] or p.b not in G[m] for m in MODES):
            acc["dropped_chain_missing"] += 1
            for m in MODES:
                missing[m] += int(p.a not in G[m] or p.b not in G[m])
            continue
        mask = np.ones(len(G["both"][p.a]), bool)
        for m in MODES:
            ga, gb = G[m][p.a], G[m][p.b]
            if len(ga) != len(mask) or len(gb) != len(mask):
                raise ValueError(f"length differs between modes: {p.a} / {p.b} ({m})")
            mask &= np.isfinite(ga) & np.isfinite(gb)
        if mask.sum() < fr.MIN_PAIR_RES:
            acc["dropped_lt_min_residues"] += 1
            continue
        oa, ob = off[p.a], off[p.b]
        rec = {"sequence": p.sequence, "a": p.a, "b": p.b, "n_res": int(mask.sum()),
               "n_res_paper": int(p.n),
               "lacs_max_a": max(oa[f"lacs_{x}"] for x in ATOMS),
               "lacs_max_b": max(ob[f"lacs_{x}"] for x in ATOMS),
               "lacs13c_max_a": max(oa[f"lacs_{x}"] for x in C13),
               "lacs13c_max_b": max(ob[f"lacs_{x}"] for x in C13),
               "flag_lacs_any_ge_0.5": _any(oa, ob, ATOMS, 0.5),
               "flag_lacs_any_ge_1": _any(oa, ob, ATOMS, 1.0),
               "flag_lacs_any_ge_2": _any(oa, ob, ATOMS, 2.0),
               "flag_lacs_13c_ge_1": _any(oa, ob, C13, 1.0),
               "flag_lacs_n_ge_1": _any(oa, ob, ("N",), 1.0),
               "flag_lacs_pairdiff_ge_1": any(abs(oa[f"lacs_signed_{x}"] - ob[f"lacs_signed_{x}"]) >= 1.0 for x in ATOMS),
               "flag_total_any_ge_1": _any(oa, ob, ATOMS, 1.0, "total")}  # fmt: skip
        for m in MODES:
            x, y = G[m][p.a][mask], G[m][p.b][mask]
            for k, v in fr._pair_stats(x, y).items():
                rec[f"{m}|{k}"] = float(v)
            rec[f"{m}|absdg"] = float(np.abs(x - y).mean())
        rows.append(rec)
        acc["residues_fixed"] += int(mask.sum())
    T = pd.DataFrame(rows)
    acc["missing_by_mode"] = missing
    acc["n_fixed_pairs"] = len(T)
    acc["n_fixed_sequences"] = int(T["sequence"].nunique())
    acc["n_fixed_pairs_with_fewer_residues"] = int(
        (T["n_res"] < T["n_res_paper"]).sum()
    )
    return T, acc


def _any(oa, ob, atoms, thr, kind="lacs") -> bool:
    """Whether either chain's |offset| (``kind``: lacs or total) reaches ``thr`` ppm on one
    of ``atoms``."""
    return any(max(oa[f"{kind}_{x}"], ob[f"{kind}_{x}"]) >= thr for x in atoms)


# ------------------------------------------------------------------------------ bootstrap
def _stats(SW: np.ndarray, X: np.ndarray) -> dict:
    """r / MAE / flip from summed sufficient statistics; median per-pair mean |dG|."""
    if SW[..., 0].sum() == 0 or len(X) == 0:
        return dict.fromkeys(METRICS, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = fr.pooled(SW)
    return {**{k: float(p[k]) for k in ("r", "mae", "flip")},
            "median_absdg": fr.weighted_median(X, np.ones(len(X)))}  # fmt: skip


def boot(
    T: pd.DataFrame, groups: dict, n_boot: int = fr.N_BOOT, seed: int = fr.SEED
) -> dict:
    """Per group and mode: the four metrics with sequence-bootstrap 95 % intervals; per
    group and contrast: paired differences. Resampling is over the sequences of ``T``, with
    the random stream of ``fig3_replicates.boot_pooled`` (``default_rng(seed)``, one
    ``integers(0, n_seq, n_seq)`` draw per resample), shared by all modes and groups."""
    seqs = T["sequence"].to_numpy()
    uniq, inv = np.unique(seqs, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[bounds[i] : bounds[i + 1]] for i in range(len(uniq))]
    S = {m: T[[f"{m}|{c}" for c in fr.STAT_COLS]].to_numpy(float) for m in MODES}
    X = {m: T[f"{m}|absdg"].to_numpy(float) for m in MODES}
    SW = {}
    for g, gm in groups.items():
        for m in MODES:
            a = np.zeros((len(uniq), S[m].shape[1]))
            np.add.at(a, inv[gm], S[m][gm])
            SW[g, m] = a
    est = {
        (g, m): _stats(SW[g, m], X[m][gm]) for g, gm in groups.items() for m in MODES
    }
    rng = np.random.default_rng(seed)
    bs = {k: {q: np.empty(n_boot) for q in METRICS} for k in est}
    for b in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        for g, gm in groups.items():
            ig = idx[gm[idx]]
            for m in MODES:
                s = _stats(SW[g, m][pick], X[m][ig])
                for q in METRICS:
                    bs[g, m][q][b] = s[q]
    out = {"n_sequences_resampled": int(len(uniq)), "groups": {}}
    for g, gm in groups.items():
        sub = T[gm]
        G_ = {"n_pairs": int(gm.sum()), "n_sequences": int(sub["sequence"].nunique()),
              "n_residues": int(sub["n_res"].sum()), "modes": {}, "contrasts": {}}  # fmt: skip
        for m in MODES:
            G_["modes"][m] = {
                **{q: est[g, m][q] for q in METRICS},
                **{
                    f"{q}_lo": float(np.nanpercentile(bs[g, m][q], 2.5))
                    for q in METRICS
                },
                **{
                    f"{q}_hi": float(np.nanpercentile(bs[g, m][q], 97.5))
                    for q in METRICS
                },
            }
        for m1, m2 in CONTRASTS:
            c = {}
            for q in METRICS:
                d = bs[g, m1][q] - bs[g, m2][q]
                c[q] = {"diff": est[g, m1][q] - est[g, m2][q],
                        "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5)),
                        "p_boot_le_0": float(np.nanmean(d <= 0))}  # fmt: skip
            G_["contrasts"][f"{m1} - {m2}"] = c
        out["groups"][g] = G_
    out["_bs"] = bs
    out["_est"] = est
    return out


def interaction(T: pd.DataFrame, flag: np.ndarray) -> dict:
    """(effect in large-offset pairs) minus (effect in the other pairs), per contrast and
    metric, from one joint bootstrap over the sequences of ``T``."""
    B = boot(T, {"large": flag, "rest": ~flag})
    bs, est = B["_bs"], B["_est"]
    out = {}
    for m1, m2 in CONTRASTS:
        c = {}
        for q in METRICS:
            dd = (bs["large", m1][q] - bs["large", m2][q]) - (
                bs["rest", m1][q] - bs["rest", m2][q]
            )
            e = (est["large", m1][q] - est["large", m2][q]) - (
                est["rest", m1][q] - est["rest", m2][q]
            )
            c[q] = {"large_minus_rest": e, "lo": float(np.nanpercentile(dd, 2.5)),
                    "hi": float(np.nanpercentile(dd, 97.5)), "p_boot_le_0": float(np.nanmean(dd <= 0))}  # fmt: skip
        out[f"{m1} - {m2}"] = c
    return out


def strip(B: dict) -> dict:
    """A :func:`boot` result without its private bootstrap arrays (keys starting with _)."""
    return {k: v for k, v in B.items() if not k.startswith("_")}


# ------------------------------------------------------------------------------ context
def label_shift(G: dict, off: dict) -> list[dict]:
    """How far each mode moves the labels of all release chains (against "both")."""
    rows = []
    ids = sorted(G["both"])
    big = {i for i in ids if max(off[i][f"lacs_{a}"] for a in ATOMS) >= LARGE_PPM}
    for m in MODES[:-1]:
        for name, sel in (
            ("all chains", ids),
            (f"LACS >= {LARGE_PPM:g} ppm", sorted(big)),
        ):
            common = [i for i in sel if i in G[m]]
            d, flip, n_ch_changed = [], 0, 0
            for i in common:
                a, b = G[m][i], G["both"][i]
                mk = np.isfinite(a) & np.isfinite(b)
                dd = np.abs(a[mk] - b[mk])
                d.append(dd)
                flip += int(((a[mk] >= sp.G_DIS) != (b[mk] >= sp.G_DIS)).sum())
                n_ch_changed += int((dd > 1e-9).any())
            d = np.concatenate(d) if d else np.array([])
            rows.append({"mode": m, "chains": name, "n_chains": len(common),
                         "n_chains_any_change": n_ch_changed, "n_residues": int(d.size),
                         "mean_absdg_vs_both": float(d.mean()), "median_absdg_vs_both": float(np.median(d)),
                         "share_residues_absdg_gt_0.1": float((d > 0.1).mean()),
                         "share_residues_flip_at_G_DIS": flip / d.size})  # fmt: skip
    return rows


# ------------------------------------------------------------------------------ tables
def agreement_rows(name: str, label: str, B: dict) -> tuple[list, list]:
    """Rows of agreement_by_mode.csv (per group and mode) and paired_differences.csv (per
    group, contrast and metric) of one :func:`boot` result."""
    A, Dd = [], []
    for g, G_ in B["groups"].items():
        for m in MODES:
            A.append({"pair_set": name, "group": g, "group_label": label, "mode": m,
                      "n_pairs": G_["n_pairs"], "n_sequences": G_["n_sequences"],
                      "n_residues": G_["n_residues"], **G_["modes"][m]})  # fmt: skip
        for c, v in G_["contrasts"].items():
            for q in METRICS:
                Dd.append({"pair_set": name, "group": g, "group_label": label, "contrast": c,
                           "metric": q, **v[q]})  # fmt: skip
    return A, Dd


# ------------------------------------------------------------------------------ main steps
def load_modes(paths: dict) -> tuple[dict, dict]:
    """``{mode: {ID: G array}}`` of every mode, and the release LACS and total offsets per
    chain (from "both")."""
    G, off = {}, None
    for m in MODES:
        G[m], o = load_scores(paths[m], offsets=(m == "both"))
        if m == "both":
            off = o
    return G, off


def chain_accounting(G: dict, paths: dict, rel: set) -> list[dict]:
    """Rows of chain_accounting.csv: per mode the chains scored, those in and missing from the
    release (``rel``), and the SHA-256 of the scores; each mode is logged."""
    chain_acc = []
    for m in MODES:
        ids = set(G[m])
        chain_acc.append({"mode": m, "n_records": len(ids), "n_in_release": len(ids & rel),
                          "n_not_in_release": len(ids - rel), "n_release_missing": len(rel - ids),
                          "ids_not_in_release": " ".join(sorted(ids - rel)),
                          "ids_release_missing": " ".join(sorted(rel - ids)),
                          "sha256": file_sha256(paths[m])})  # fmt: skip
        log(
            f"[{m}] {len(ids)} chains; not in release {len(ids - rel)}; release chains missing {len(rel - ids)}"
        )
    return chain_acc


def lacs_offset_mismatches(paths: dict, off: dict, rel: set) -> int:
    """Release chains whose LACS offsets differ (by > 1e-9 ppm) between modes lacs and both.
    The offsets are computed on the raw shifts, so the two modes must agree; the lacs run is
    re-read with offsets to check."""
    _, off_lacs = load_scores(paths["lacs"], offsets=True)
    return sum(
        1 for i in rel & set(off_lacs)
        if any(abs(off_lacs[i][f"lacs_signed_{x}"] - off[i][f"lacs_signed_{x}"]) > 1e-9 for x in ATOMS)
    )  # fmt: skip


def check_against_boot_pooled(T: pd.DataFrame, B_all: dict) -> dict:
    """Per mode, whether :func:`boot` on all pairs gives the r and interval of
    ``fig3_replicates.boot_pooled`` (they share its random stream)."""
    chk = {}
    for m in MODES:
        Tm = T[["sequence"]].copy()
        for c in fr.STAT_COLS:
            Tm[c] = T[f"{m}|{c}"]
        r_ = fr.boot_pooled(Tm)
        mine = B_all["groups"]["all"]["modes"][m]
        chk[m] = bool(np.allclose([r_["r"], r_["r_lo"], r_["r_hi"]], [mine["r"], mine["r_lo"], mine["r_hi"]], rtol=0, atol=1e-12))  # fmt: skip
    return chk


def interaction_rows(name: str, inter: dict, inter_c13: dict) -> list[dict]:
    """Rows of offset_interaction.csv: the large-offset and (post hoc) 13C splits, per
    contrast and metric."""
    I_rows = []
    for split, I_ in (
        ("large_minus_rest", inter),
        ("c13_minus_rest (post hoc)", inter_c13),
    ):
        for c, v in I_.items():
            for q in METRICS:
                I_rows.append({"pair_set": name, "split": split, "contrast": c, "metric": q, **v[q]})  # fmt: skip
    return I_rows


def sensitivity_rows(name: str, T: pd.DataFrame) -> list[dict]:
    """Rows of offset_split_sensitivity.csv: per flag of :data:`SENSITIVITY`, the flagged
    pairs and the rest each with their own bootstrap (r per mode, dr against none)."""
    S_rows = []
    for key, desc in SENSITIVITY:
        f_ = T[f"flag_{key}"].to_numpy(bool)
        for sub, lab in ((f_, "flagged"), (~f_, "rest")):
            if sub.sum() == 0:
                continue
            Bs = strip(
                boot(
                    T[sub].reset_index(drop=True),
                    {lab: np.ones(int(sub.sum()), bool)},
                )
            )["groups"][lab]
            row = {"pair_set": name, "flag": key, "flag_definition": desc, "subset": lab,
                   "n_pairs": Bs["n_pairs"], "n_sequences": Bs["n_sequences"]}  # fmt: skip
            for m in MODES:
                row[f"r_{m}"] = Bs["modes"][m]["r"]
            for c in ("both - none", "lacs - none", "potenci-only - none"):
                v = Bs["contrasts"][c]["r"]
                tag = c.replace(" - ", "_minus_").replace("-", "_")
                row[f"dr_{tag}"], row[f"dr_{tag}_lo"], row[f"dr_{tag}_hi"] = (
                    v["diff"],
                    v["lo"],
                    v["hi"],
                )
            S_rows.append(row)
    return S_rows


def anonymised_pairs(name: str, T: pd.DataFrame) -> pd.DataFrame:
    """The fixed pair table of one pair set for pairs_fixed.csv, the sequence replaced by the
    first 12 hex digits of its SHA-1."""
    Tf = T.copy()
    Tf.insert(0, "pair_set", name)
    Tf["sequence"] = [hashlib.sha1(s.encode()).hexdigest()[:12] for s in Tf["sequence"]]
    return Tf.rename(columns={"sequence": "sequence_sha1_12"})


def log_main_table(A: pd.DataFrame, Dd: pd.DataFrame, I_rows: list[dict]) -> None:
    """Log the agreement per pair set, group and mode with the paired differences of r and
    the median |dG|, then the large-offset interactions."""
    for (ps, g), sub in A.groupby(["pair_set", "group_label"], sort=False):
        log(
            f"\n== {ps} | {g} | {int(sub.n_pairs.iloc[0])} pairs, {int(sub.n_sequences.iloc[0])} sequences, {int(sub.n_residues.iloc[0])} residues"
        )
        for r in sub.itertuples():
            log(f"  {r.mode:13s} r {r.r:.3f} [{r.r_lo:.3f}, {r.r_hi:.3f}]  median per-pair |dG| {r.median_absdg:.4f} "
                f"[{r.median_absdg_lo:.4f}, {r.median_absdg_hi:.4f}]  MAE {r.mae:.4f}  flip {100 * r.flip:.1f} %")  # fmt: skip
        dsub = Dd[
            (Dd.pair_set == ps)
            & (Dd.group_label == g)
            & Dd.metric.isin(["r", "median_absdg"])
        ]
        for r in dsub.itertuples():
            log(f"    {r.contrast:22s} d{r.metric:13s} {r.diff:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]  P(boot <= 0) {r.p_boot_le_0:.3f}")  # fmt: skip
    for r in I_rows:
        if r["metric"] in ("r", "median_absdg"):
            log(f"[{r['pair_set']}] {r['split']} {r['contrast']:22s} d{r['metric']}: "
                f"{r['large_minus_rest']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")  # fmt: skip


def write_tables(out, counts: dict, results: dict) -> None:
    """Write the CSV tables of the run to ``out``: ``{file name: frame}``, the
    ``counts`` as they are and the ``results`` rounded to 6 decimals."""
    for name, frame in counts.items():
        frame.to_csv(out / name, index=False)
    for name, frame in results.items():
        frame.round(6).to_csv(out / name, index=False)


def main(argv=None) -> None:
    """Re-score comparison of the four modes on the paper's replicate pairs; see the module
    docstring for the statistics and outputs."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--ablation",
        type=Path,
        default=pc.env_path("TRIZOD_REREF_ABLATION", DEFAULT_ABLATION),
    )
    ap.add_argument(
        "--both", type=Path, default=sp.BUNDLE / "scores" / "unfiltered" / "scores.json"
    )
    ap.add_argument("--out", type=Path, default=None, help="default: --ablation")
    a = ap.parse_args(argv)
    out = a.out or a.ablation
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    paths = {m: a.ablation / "scored" / m / "scores.json" for m in MODES[:-1]}
    paths["both"] = a.both
    log(f"ablation {a.ablation} | release bundle {sp.BUNDLE} | Parquet {sp.PQ_MAIN}")

    # --- labels per mode, chain accounting
    G, off = load_modes(paths)
    rel = set(G["both"])
    chain_acc = chain_accounting(G, paths, rel)
    in_all = set.intersection(*(set(G[m]) for m in MODES))
    log(f"chains scored in every mode: {len(in_all)} of {len(rel)} release chains")
    lacs_mismatch = lacs_offset_mismatches(paths, off, rel)
    log(
        f"chains whose LACS offsets differ between modes lacs and both: {lacs_mismatch}"
    )

    # --- the paper's pairs (release labels) and the fixed residue-pair set
    D = fr.Data()
    PP = paper_pairs(D)
    results = {"pair_sets": {}, "verification": {}}
    acc_rows, A_rows, D_rows, I_rows, S_rows, fixed = [], [], [], [], [], []
    for name, P in PP.items():
        # reproduction of the paper's numbers on its own pairs and masks ("both" = release)
        ref = fr.boot_pooled(P)
        T, acc = fix_pairs(P, G, off)
        acc_rows.append({"pair_set": name, **{k: v for k, v in acc.items() if k != "missing_by_mode"},
                         **{f"pairs_with_chain_missing_in_{m}": v for m, v in acc["missing_by_mode"].items()}})  # fmt: skip
        log(f"[{name}] paper pairs {acc['n_paper_pairs']} ({acc['n_paper_sequences']} sequences): "
            f"r(release) {ref['r']:.3f} [{ref['r_lo']:.3f}, {ref['r_hi']:.3f}], "
            f"median per-pair |dG| {fr.weighted_median(P['pair_mean_absdg'].to_numpy(), np.ones(len(P))):.3f}; "
            f"fixed set {acc['n_fixed_pairs']} pairs ({acc['n_fixed_sequences']} sequences), "
            f"dropped: chain missing {acc['dropped_chain_missing']}, < {fr.MIN_PAIR_RES} residues "
            f"{acc['dropped_lt_min_residues']}; residues {acc['residues_paper']} -> {acc['residues_fixed']}")  # fmt: skip
        flag = T["flag_lacs_any_ge_1"].to_numpy(bool)
        B_all = boot(T, {"all": np.ones(len(T), bool)})
        B_big = boot(
            T[flag].reset_index(drop=True),
            {"large_offset": np.ones(int(flag.sum()), bool)},
        )
        B_rest = boot(
            T[~flag].reset_index(drop=True), {"rest": np.ones(int((~flag).sum()), bool)}
        )
        # the paired bootstrap shares boot_pooled's random stream: identical intervals
        chk = check_against_boot_pooled(T, B_all)
        log(f"[{name}] paired bootstrap == fig3_replicates.boot_pooled per mode: {chk}")
        inter = interaction(T, flag)
        # post hoc (after the pre-specified split above): the large-offset pairs split by
        # nucleus -- a 13C LACS offset >= 1 ppm in either chain, or only a 15N one (no 1H
        # LACS offset reaches 1 ppm) -- with the c13 effect against the pairs below 1 ppm
        c13 = T["flag_lacs_13c_ge_1"].to_numpy(bool)
        n_only = flag & ~c13
        B_c13 = boot(
            T[c13].reset_index(drop=True), {"c13": np.ones(int(c13.sum()), bool)}
        )
        B_n = boot(T[n_only].reset_index(drop=True), {"n_only": np.ones(int(n_only.sum()), bool)})  # fmt: skip
        keep = c13 | ~flag
        inter_c13 = interaction(T[keep].reset_index(drop=True), c13[keep])
        both13 = (T["lacs13c_max_a"] >= LARGE_PPM) & (T["lacs13c_max_b"] >= LARGE_PPM)
        results["pair_sets"][name] = {
            "definition": PAIR_SETS[name],
            "accounting": acc,
            "release_on_paper_pairs": {k: ref[k] for k in ("n_pairs", "n_sequences", "n_residues", "r", "r_lo", "r_hi", "mae", "flip")}
            | {"median_absdg": fr.weighted_median(P["pair_mean_absdg"].to_numpy(), np.ones(len(P)))},
            "all": strip(B_all),
            "large_offset": strip(B_big),
            "rest": strip(B_rest),
            "large_minus_rest": inter,
            "offset_classes_post_hoc": {"c13": strip(B_c13), "n_only": strip(B_n),
                                        "c13_minus_rest": inter_c13,
                                        "c13_pairs_both_chains_flagged": int((both13 & c13).sum()),
                                        "c13_pairs_one_chain_flagged": int((~both13 & c13).sum())},
            # chains that carry a LACS offset >= LARGE_PPM (their partners need not)
            "n_large_offset_chains": int(len(set(T.loc[flag & (T.lacs_max_a >= LARGE_PPM), "a"])
                                             | set(T.loc[flag & (T.lacs_max_b >= LARGE_PPM), "b"]))),
            "n_chains_in_large_offset_pairs": int(len(set(T.loc[flag, "a"]) | set(T.loc[flag, "b"]))),
        }  # fmt: skip
        results["verification"][f"{name}_boot_equals_boot_pooled"] = chk
        for B, lab in ((B_all, "all pairs"), (B_big, f"either chain LACS >= {LARGE_PPM:g} ppm"),
                       (B_rest, f"both chains LACS < {LARGE_PPM:g} ppm"),
                       (B_c13, f"either chain 13C LACS >= {LARGE_PPM:g} ppm (post hoc)"),
                       (B_n, f"LACS >= {LARGE_PPM:g} ppm on 15N only (post hoc)")):  # fmt: skip
            A_, D_ = agreement_rows(name, lab, strip(B))
            A_rows += A_
            D_rows += D_
        I_rows += interaction_rows(name, inter, inter_c13)
        S_rows += sensitivity_rows(name, T)
        fixed.append(anonymised_pairs(name, T))

    LS = label_shift(G, off)
    for r in LS:
        log(f"[label shift {r['mode']} vs both, {r['chains']}] mean |dG| {r['mean_absdg_vs_both']:.4f}, "
            f"residues |dG| > 0.1: {100 * r['share_residues_absdg_gt_0.1']:.1f} %, flips at G_DIS "
            f"{100 * r['share_residues_flip_at_G_DIS']:.1f} % ({r['n_chains']} chains)")  # fmt: skip

    # --- print the main table
    A = pd.DataFrame(A_rows)
    Dd = pd.DataFrame(D_rows)
    log_main_table(A, Dd, I_rows)

    # --- write
    inputs = {**{f"scores_{m}": paths[m] for m in MODES}, "parquet_main": sp.PQ_MAIN,
              "parquet_shifts": sp.PQ_SHIFTS,
              **{f"bundle_scores_{t}": sp.BUNDLE / "scores" / t / "scores.json" for t in sp.TIERS},
              "run_scoring_sh": a.ablation / "scripts" / "run_scoring.sh",
              "run_scoring_log": a.ablation / "logs" / "run_scoring.log",
              "subset_check": a.ablation / "subset_check" / "check_result.json"}  # fmt: skip
    sub_chk = inputs["subset_check"]
    results.update({
        "what": __doc__.splitlines()[0],
        "date": time.strftime("%Y-%m-%d"),
        "code": git_state(),
        "inputs": {k: str(v) for k, v in inputs.items()},
        "input_sha256": {k: file_sha256(v) if Path(v).is_file() else None for k, v in inputs.items()},
        "scoring": scoring_runs(a.ablation),
        "subset_check": json.loads(sub_chk.read_text()) if sub_chk.is_file() else None,
        "parameters": {"modes": MODES, "contrasts": [f"{x} - {y}" for x, y in CONTRASTS],
                       "n_boot": fr.N_BOOT, "seed": fr.SEED, "seed_condition_pairs": fr.SEED + 1,
                       "pair_cap": fr.PAIR_CAP, "min_pair_residues": fr.MIN_PAIR_RES,
                       "same_condition": fr.SAME, "G_DIS": sp.G_DIS, "large_offset_ppm": LARGE_PPM,
                       "large_offset_rule": "either chain: |lacs_off_<A>_ppm| >= 1 ppm for some backbone atom type A (release LACS offsets)",
                       "sensitivity": dict(SENSITIVITY)},
        "chains": {"release": len(rel), "scored_in_every_mode": len(in_all),
                   "lacs_offsets_differ_lacs_vs_both": lacs_mismatch,
                   "per_mode": [{k: v for k, v in r.items() if not k.startswith("ids_")} for r in chain_acc]},
        "label_shift_vs_release": LS,
    })  # fmt: skip
    results["runtime_s"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(
        json.dumps(clean(results), indent=1, allow_nan=False)
    )
    write_tables(
        out,
        counts={
            "chain_accounting.csv": pd.DataFrame(chain_acc),
            "pair_accounting.csv": pd.DataFrame(acc_rows),
        },
        results={
            "agreement_by_mode.csv": A,
            "paired_differences.csv": Dd,
            "offset_interaction.csv": pd.DataFrame(I_rows),
            "offset_split_sensitivity.csv": pd.DataFrame(S_rows),
            "label_shift_vs_release.csv": pd.DataFrame(LS),
            "pairs_fixed.csv": pd.concat(fixed, ignore_index=True),
        },
    )
    log(f"\ninputs (SHA-256): {json.dumps(results['input_sha256'], indent=1)}")
    log(f"code: {json.dumps(results['code'])}")
    log(f"scoring runs: {json.dumps(results['scoring'])}")
    log(f"done in {results['runtime_s']} s -> {out}")
    (out / "log.txt").write_text("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
