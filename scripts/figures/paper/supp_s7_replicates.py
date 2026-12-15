#!/usr/bin/env python3
"""Supplementary Fig. S7 -- neither fewer disordered residues nor more shifts explain why
stricter tiers agree better; non-native states stand out among the chains they remove.

The BMRB holds many independent measurements of the same protein. Fig. 1c shows that such
replicates agree better in stricter tiers; this figure backs the two sentences of Results
section 3 that test what drives the gain. Since 13 Dec 2026 (author review: the nine panels of
the 12 Nov 2026 layout were hard to parse) three panels in one row, one row per tier as Fig. 1c,
each with a statement title (``sp.panel_title``):
  a  residue-level replicate r per cumulative tier, as measured (Fig. 1c) and reweighted to the
     G distribution of the unfiltered tier (``fig3_replicates.variance_matched_r``; the
     ``\\rRepFigMatched*`` macros);
  b  the median leave-one-entry-out deviation of a chain from the consensus of its replicates,
     per cumulative tier (the deviation analysis of d);
  c  the median of b within each class of the chain's median shift count k, one trace per
     class across the tiers;
  d  (second row, since 14 Dec 2026: author review ME-85 merged Supplementary Fig. 21 into
     this figure) the properties of the chains that only the unfiltered tier keeps, among
     those that disagree with their replicates and those that agree
     (``fig3b_conditions.draw_flags_on``, axes under b and c).

Still computed and written to the data files, but no longer drawn: the exclusive strata, the
share of chains deviating by > 0.1, the share of residues with the opposite label, the cap on
pairs per sequence (``S7_cap_sensitivity_*.csv``), the residue-level r of pairs under the same
or different pH or temperature with and without state differences (:func:`condition_r`,
``S7_condition_r.csv``) and the paired shift-count test with a leave-pair-out consensus
(:func:`kpaired_lpo`, ``S7_kpaired_lpo.csv``).

The figure draws ONE replicate definition, that of Fig. 1c (``fig3_replicates.py``:
non-bound chains, consensus of the replicates from OTHER entries, tier-specific labels;
scope "fig3" below). The all-chains definition (scope "all_chains": all chains, bound
or not, consensus of all other chains of the sequence) is still computed and written to
the data files, but not drawn. make_numbers.py has no replicate analysis of its own: it
writes the Fig. 1c definition through ``fig3_replicates.py`` (``\\repDevFig*``), the
paired shift-count test through ``fig2a_kpaired.py`` (``\\kpair*``) and the headroom
through ``supp_s10_baselines.tier_ceilings``, whose pairs are :func:`replicate_pairs`.
``supp_s10_baselines.py`` imports ``replicate_pairs``,
``PAIR_CAP`` and ``MIN_PAIR_RES``; make_numbers.py reads ``SEED`` and ``PAIR_CAP`` (keep
the names).

Shift-count classes of panel c: chain median k <= 12, 12.5-17 and 17.5-21 (``K_LABELS``;
the bins are right-closed and a median k can be a half-integer),
NOT the classes of Fig. 3c (<= 6, 7-15, 16-21): these are the strata that Methods and
the Supplementary Notes quote (``\\repDevFig*KLow/KMid/KHigh``, from
``fig3_replicates.K_BINS``), and no strict chain has a median k of 6 or less.

Definitions of the all-chains scope (data files only) and of the leave-pair-out test:

* **Tier membership.** A chain's *strictest tier* is the strictest tier whose
  ``scores/<tier>/scores.json`` scores it. *Cumulative* tier t (what a user selecting t
  gets) holds every chain whose strictest tier is t or stricter. The *exclusive*
  stratum t holds only chains whose strictest tier is t; its "unfiltered" stratum
  therefore holds only chains that FAIL the tolerant filters, and is never a
  "without filtering" baseline.
* **Leave-one-out (LOO) deviation** (port of ``trust_first/rep_tier_k.py``). Sequences
  scored in >= 3 distinct BMRB entries (all chains, bound or not); for each chain the
  per-residue consensus is the median G of the group's other chains; a residue is
  comparable when the chain is scored there and >= 2 other chains are. Chains need
  >= 5 comparable residues. Deviation = mean |G - consensus|; flip = share of residues
  on opposite sides of the binary cut (disordered at G >= G_DIS); chain k = median shift
  count over comparable residues.
  Labels are the release (unfiltered) labels; a sensitivity check re-reads each
  chain's own tier label (only the tolerant tier differs, writing-plan fix (c)).
* **Residue-level replicate r** (port of ``user_first/ceiling_and_baseline.py``).
  Non-bound chains with identical sequence from different entries; candidate pairs
  shuffled once per sequence (``random.Random(0)``), identical-data re-depositions
  (``fig3_replicates.redeposition_pairs``) dropped, and capped at 20 per sequence;
  a pair needs >= 10 co-scored residues and counts at every tier that contains both
  chains. r is the pooled Pearson correlation over residues. The *variance-matched*
  r re-weights residues so that the distribution of the pair-mean G (10 bins on
  [0, 1]) equals the strict tier's, a check that a higher r is not just a narrower
  or wider G range. The cap sensitivity re-runs the same shuffled order with caps
  5 / 10 / 20 / 50 / none.
* **Leave-pair-out paired-k test.** The pair sample of Fig. 3b (``fig2a_kpaired.py``:
  non-bound chains, <= 30 pairs per sequence, seed 0, different entries, no
  re-depositions), restricted
  to sequences with >= 3 chains. Each residue's ordered (G < G_ORD) / disordered
  (G >= G_CONF; < 0.3 / > 0.7 until 17 Nov 2026) state comes either from the consensus
  over all chains of the sequence (Fig. 3b) or from the consensus over all chains EXCEPT
  the two in the pair (leave-pair-out),
  which removes the weak circularity of a state defined partly by the pair itself.

Bootstrap 95 % confidence intervals resample sequences (1,000 replicates, seed 0),
because chains and pairs of one sequence are not independent.

Run (code worktree root):
    uv run --extra figures --with pyarrow python scripts/figures/paper/supp_s7_replicates.py \
        --out-dir <draft>/Figures/paper
Outputs: <out-dir>/S7.pdf and <out-dir>/suppfigs_b_data/S7_*.csv / S7_summary.json
(``S7_condition_r.csv``: the condition classes, not drawn).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_replicates as fr
import fig3b_conditions as fb
import style_paper as sp

SEED = fr.SEED  # 0
N_BOOT = 1000
MIN_LOO_RES = 5
MIN_PAIR_RES = fr.MIN_PAIR_RES  # 10
PAIR_CAP = fr.PAIR_CAP  # 20
CAPS = [5, 10, 20, 50, None]
# chain median k classes of panel c = fig3_replicates.K_BINS (quoted in Methods and the
# Supplementary Notes); they differ from the Fig. 3c classes (<= 6, 7-15, 16-21)
K_EDGES = [0, 12, 17, 21]
K_LABELS = ["≤12", "12.5–17", "17.5–21"]
# paired-k test (Fig. 3b definitions, fig2a_kpaired.py)
KP_MAX_PAIRS = 30
KP_ORD, KP_DIS = sp.G_ORD, sp.G_CONF  # = fig2a_kpaired.ORDERED_MAX / DISORDERED_MIN
KP_EDGES = [-0.5, 0.5, 3, 6, 9, 21]
KP_LABELS = ["0", "1–3", "4–6", "7–9", "≥10"]

DATA_SUBDIR = "suppfigs_b_data"  # under --out-dir
COLUMNS = [
    "id",
    "entry_id",
    "sequence",
    "is_bound",
    "gscores",
    "zscores",
    "k",
    "ph",
    "temperature",
]


# ------------------------------------------------------------------------------ data
def load():
    """``(df, tier_ids)``: the release columns of ``COLUMNS`` with each chain's strictest
    tier (``tier``) and its rank (``trank``), and ``{tier: IDs}``."""
    df = sp.load_main(COLUMNS)
    tier_ids = sp.load_tier_ids()
    strictest = sp.strictest_tier(tier_ids)
    df["tier"] = df["id"].map(strictest)
    df["trank"] = df["tier"].map(sp.RANK)
    assert df["tier"].notna().all()
    return df, tier_ids


def loo_table(df: pd.DataFrame, tier_labels: dict | None = None) -> pd.DataFrame:
    """Per-chain LOO deviation (release labels); with ``tier_labels`` also the deviation
    of the chain's own tier-t label at every cumulative tier t it belongs to."""
    rows = []
    grp = df.groupby("sequence").filter(lambda g: g.entry_id.nunique() >= 3)
    for seq, g in grp.groupby("sequence"):
        G = np.vstack([sp.arr(x) for x in g.gscores])
        K = np.vstack([sp.arr(x) for x in g.k])
        ids = list(g["id"])
        for j in range(len(g)):
            others = np.delete(G, j, axis=0)
            with np.errstate(all="ignore"):
                n_ok = (~np.isnan(others)).sum(0)
                cons = np.nanmedian(others, axis=0)
            m = ~np.isnan(G[j]) & (n_ok >= 2)
            if m.sum() < MIN_LOO_RES:
                continue
            d = np.abs(G[j][m] - cons[m])
            row = {
                "id": ids[j],
                "sequence": seq,
                "tier": g["tier"].iloc[j],
                "trank": int(g["trank"].iloc[j]),
                "bound": bool(g["is_bound"].iloc[j]),
                "dev": float(d.mean()),
                "flip": float(np.mean((G[j][m] >= sp.G_DIS) != (cons[m] >= sp.G_DIS))),
                "medk": float(np.nanmedian(K[j][m])),
                "n_res": int(m.sum()),
            }
            if tier_labels is not None:
                base = n_ok >= 2
                for t in sp.TIERS[: row["trank"] + 1]:
                    own = tier_labels[t][ids[j]]["gscores"]
                    mt = base & ~np.isnan(own)
                    row[f"dev_{t}"] = (
                        float(np.abs(own[mt] - cons[mt]).mean())
                        if mt.sum() >= MIN_LOO_RES
                        else np.nan
                    )
            rows.append(row)
    L = pd.DataFrame(rows)
    L["kbin"] = pd.cut(L["medk"], K_EDGES, labels=K_LABELS)
    return L


def stratum(L: pd.DataFrame, t: str, mode: str) -> pd.DataFrame:
    """Rows of the all-chains LOO table ``L`` in tier ``t``: chains whose strictest tier is
    ``t`` (``mode`` "exclusive") or ``t`` or stricter (cumulative)."""
    j = sp.RANK[t]
    return L[L.trank == j] if mode == "exclusive" else L[L.trank >= j]


def boot_median(sub: pd.DataFrame, col="dev"):
    """Median of ``col`` with a sequence-bootstrap CI: ``(median, lo, hi)``."""
    return fr.boot_median_by_seq(sub, col, n_boot=N_BOOT, seed=SEED)


def boot_share(sub: pd.DataFrame, values: np.ndarray):
    """Mean of ``values`` (one per chain) with a sequence-bootstrap CI."""
    return fr.boot_mean_by_seq(sub.assign(_v=values), "_v", n_boot=N_BOOT, seed=SEED)


def stratum_fig3(Lf: pd.DataFrame, t: str, mode: str) -> pd.DataFrame:
    """LOO table of fig3_replicates (one row per chain and cumulative tier): cumulative = rows of tier t;
    exclusive = rows of tier t whose strictest tier is t."""
    sub = Lf[Lf.tier == t]
    return sub if mode == "cumulative" else sub[sub.strictest == t]


def definitions(L: pd.DataFrame, Lf: pd.DataFrame) -> dict:
    """The two replicate scopes: ``{scope: (LOO table, stratum function)}``."""
    return {"fig3": (Lf, stratum_fig3), "all_chains": (L, stratum)}


def summarise_loo(defs: dict) -> pd.DataFrame:
    """Per scope, mode and tier: median LOO deviation, share of chains deviating by
    > 0.1 and flip rate, each with a sequence-bootstrap CI."""
    rows = []
    for scope, (S, strat) in defs.items():
        for mode in ("exclusive", "cumulative"):
            for t in sp.TIERS:
                sub = strat(S, t, mode)
                med, lo, hi = boot_median(sub)
                gt, gt_lo, gt_hi = boot_share(sub, (sub.dev > 0.1).to_numpy(float))
                fl, fl_lo, fl_hi = boot_share(sub, sub.flip.to_numpy(float))
                row = {"scope": scope, "mode": mode, "tier": t, "n_chains": len(sub),
                       "n_sequences": sub.sequence.nunique(), "median_dev": med,
                       "median_dev_lo": lo, "median_dev_hi": hi, "share_dev_gt_0.1": gt,
                       "share_lo": gt_lo, "share_hi": gt_hi, "flip": fl, "flip_lo": fl_lo,
                       "flip_hi": fl_hi}  # fmt: skip
                if mode == "cumulative" and f"dev_{t}" in sub:
                    row["median_dev_tier_labels"] = float(sub[f"dev_{t}"].median())
                rows.append(row)
    return pd.DataFrame(rows)


def k_table(defs: dict) -> pd.DataFrame:
    """Per scope, mode, tier and chain median k class: chains and median LOO deviation."""
    rows = []
    for scope, (S, strat) in defs.items():
        for mode in ("exclusive", "cumulative"):
            for t in sp.TIERS:
                sub = strat(S, t, mode)
                for kb in K_LABELS:
                    s = sub[sub.kbin == kb]
                    rows.append({"scope": scope, "mode": mode, "tier": t, "kbin": kb,
                                 "n_chains": len(s), "median_dev": float(s.dev.median()) if len(s) else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


# -------------------------------------------------------------- residue-level pairs
def replicate_pairs(df: pd.DataFrame, cap: int | None = PAIR_CAP):
    """The residue-level replicate pairs (non-bound, different entries, the seeded
    candidate order of ``fig3_replicates``, re-depositions dropped, cap); also the
    headroom sample of ``supp_s10_baselines``.

    Returns a list of dicts with the co-scored residues and the strictest tier both
    chains share."""
    rng = random.Random(SEED)
    redep = fr.redeposition_pairs(df)
    out = []
    nb = df[~df["is_bound"].astype(bool)]
    for seq, sub in nb.groupby("sequence"):
        if sub["entry_id"].nunique() < 2:
            continue
        rec = {r["id"]: r for r in sub.to_dict("records")}
        # the candidate order and draw of fig3_replicates (re-depositions leave the drawn
        # order before the cap, so the seeded stream is unchanged)
        cand = [(rec[a], rec[b]) for a, b in fr._seq_pairs(sub, rng, redep)]
        for a, b in cand if cap is None else cand[:cap]:
            ga, gb = sp.arr(a["gscores"]), sp.arr(b["gscores"])
            m = ~np.isnan(ga) & ~np.isnan(gb)
            if m.sum() < MIN_PAIR_RES:
                continue
            both = min(a["trank"], b["trank"])
            cond = fr.condition_class(
                float(sp.abs_diff(a["ph"], b["ph"])),
                float(sp.abs_diff(a["temperature"], b["temperature"])),
            )
            out.append({"sequence": seq, "a": a["id"], "b": b["id"], "both": int(both),
                        "x": ga[m], "y": gb[m], "same": cond == "same",
                        "diff": cond == "different"})  # fmt: skip
    return out


N_GBINS = 10


def share_above(p: np.ndarray, cut: float) -> float:
    """Share of the pair-mean-G bin mass above ``cut``, linear within the bin holding it."""
    x = round(cut * N_GBINS, 9)
    i = min(int(np.floor(x)), N_GBINS - 1)
    return float(p[i + 1 :].sum() + (1 - (x - i)) * p[i])


def pair_bin_stats(p) -> np.ndarray:
    """(N_GBINS, 6) sums n, sx, sy, sxx, syy, sxy per pair-mean-G bin."""
    x, y = p["x"], p["y"]
    b = np.clip(((x + y) / 2 * N_GBINS).astype(int), 0, N_GBINS - 1)
    S = np.zeros((N_GBINS, 6))
    for col, v in enumerate((np.ones_like(x), x, y, x * x, y * y, x * y)):
        np.add.at(S[:, col], b, v)
    return S


def r_from(S: np.ndarray, wbin: np.ndarray | None = None) -> float:
    """Pooled Pearson r from per-bin sums (optionally re-weighted per bin)."""
    w = np.ones(N_GBINS) if wbin is None else wbin
    n, sx, sy, sxx, syy, sxy = (S * w[:, None]).sum(0)
    cov = sxy / n - sx * sy / n**2
    return float(cov / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2)))


def tier_r_table(pairs, ref_tier="strict") -> tuple[pd.DataFrame, dict]:
    """Raw and variance-matched r per cumulative tier with sequence-bootstrap CIs."""
    seqs = np.array([p["sequence"] for p in pairs])
    both = np.array([p["both"] for p in pairs])
    BS = np.stack([pair_bin_stats(p) for p in pairs])  # (pairs, bins, 6)
    per_tier = {}
    for t in sp.TIERS:
        m = both >= sp.RANK[t]
        uniq, inv = np.unique(seqs[m], return_inverse=True)
        SW = np.zeros((len(uniq), N_GBINS, 6))
        np.add.at(SW, inv, BS[m])
        per_tier[t] = SW
    ref = per_tier[ref_tier].sum(0)[:, 0]
    pref = ref / ref.sum()
    rows = []
    rng = np.random.default_rng(SEED)
    for t in sp.TIERS:
        SW = per_tier[t]
        tot = SW.sum(0)
        p = tot[:, 0] / tot[:, 0].sum()
        wbin = np.divide(pref, p, out=np.zeros_like(p), where=p > 0)
        est, est_vm = r_from(tot), r_from(tot, wbin)
        bs, bs_vm = [], []
        for _ in range(N_BOOT):
            S = SW[rng.integers(0, len(SW), len(SW))].sum(0)
            pb = S[:, 0] / S[:, 0].sum()
            wb = np.divide(pref, pb, out=np.zeros_like(pb), where=pb > 0)
            bs.append(r_from(S))
            bs_vm.append(r_from(S, wb))
        rows.append({"tier": t, "n_pairs": int((both >= sp.RANK[t]).sum()), "n_sequences": len(SW),
                     "n_residues": int(tot[:, 0].sum()), "r": est, "r_lo": np.percentile(bs, 2.5),
                     "r_hi": np.percentile(bs, 97.5), "r_varmatched": est_vm,
                     "r_varmatched_lo": np.percentile(bs_vm, 2.5), "r_varmatched_hi": np.percentile(bs_vm, 97.5),
                     f"share_pairmeanG_ge_{sp.G_DIS:.2f}": share_above(p, sp.G_DIS)})  # fmt: skip
    return pd.DataFrame(rows), {
        "ref_tier": ref_tier,
        "ref_bin_share": pref.round(4).tolist(),
    }


def cap_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled residue-level r per cumulative tier (all-chains scope) for each cap of
    ``CAPS`` on the pairs per sequence."""
    rows = []
    for cap in CAPS:
        pairs = replicate_pairs(df, cap)
        both = np.array([p["both"] for p in pairs])
        for t in sp.TIERS:
            sel = [p for p, b in zip(pairs, both) if b >= sp.RANK[t]]
            x = np.concatenate([p["x"] for p in sel])
            y = np.concatenate([p["y"] for p in sel])
            rows.append({"cap": "none" if cap is None else cap, "tier": t, "n_pairs": len(sel),
                         "r": float(np.corrcoef(x, y)[0, 1])})  # fmt: skip
    return pd.DataFrame(rows)


def fig3_residue_r(D) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fig. 4c residue-level r (pairs capped per sequence AND tier) with sequence-bootstrap
    CIs and the r variance-matched to the unfiltered tier; plus the cap sensitivity."""
    P = fr.pair_table(D, cap=fr.PAIR_CAP)
    ref = P[P.tier == "unfiltered"]
    rows = []
    for t in sp.TIERS:
        sub = P[P.tier == t]
        b = fr.boot_pooled(sub)
        b.update(
            {"tier": t, "r_varmatched_unfiltered": fr.variance_matched_r(sub, ref)}
        )
        rows.append(b)
    caps = []
    for cap in CAPS:
        Pc = (
            P
            if cap == fr.PAIR_CAP
            else fr.pair_table(D, cap=10**9 if cap is None else cap)
        )
        for t in sp.TIERS:
            sub = Pc[Pc.tier == t]
            caps.append({"cap": "none" if cap is None else cap, "tier": t, "n_pairs": len(sub),
                         "r": float(fr.pooled(sub[fr.STAT_COLS].to_numpy(float))["r"])})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(caps)


# ------------------------------------------- condition classes and re-depositions
def condition_r(D) -> pd.DataFrame:
    """Panel g: residue-level r of replicate pairs under the same or different pH or
    temperature (shift-count matched, sequence bootstrap), for all pairs and for pairs
    without a state difference -- the r column of the old Fig. 3b and the
    ``\\condRFig*`` macros. Fig. 4a draws |dG| of the same pairs."""
    import fig3b_conditions as f3b

    C = fr.condition_pairs(D)
    rows = []
    for block, Cb in (("all", C), ("clean", f3b.state_clean_pairs(D, C))):
        b = fr.boot_conditions(Cb, matched=True)
        for cond in ("same", "different"):
            d = b[cond]
            rows.append({"block": block, "cond": cond, "n_pairs": d["n_pairs"],
                         "n_sequences": d["n_sequences"], "r": d["r"], "r_lo": d["r_lo"],
                         "r_hi": d["r_hi"], "median_absdg": d["median_absdg"]})  # fmt: skip
    return pd.DataFrame(rows)


# --------------------------------------------------------- leave-pair-out paired k
def kpaired_lpo(df: pd.DataFrame) -> pd.DataFrame:
    """Fig. 3b pair sample; per residue: dk, dZ, dG, consensus with and without the pair.
    Re-deposition pairs are dropped like same-entry pairs, after the seeded draw."""
    nb = df[~df["is_bound"].astype(bool)]
    redep = fr.redeposition_pairs(df)
    out = []
    for G, Z, K, cons, a, b, ix, hi, lo in fr.iter_kpairs(
        nb, redep, KP_MAX_PAIRS, SEED
    ):
        rest = [i for i in range(len(G)) if i not in (a, b)]
        if rest:
            with np.errstate(all="ignore"):
                cons_lpo = np.nanmedian(G[rest], axis=0)
        else:
            cons_lpo = np.full(G.shape[1], np.nan)
        out.append(pd.DataFrame({"dk": np.abs(K[a, ix] - K[b, ix]), "dZ": Z[hi[ix], ix] - Z[lo[ix], ix],
                                 "dG": G[hi[ix], ix] - G[lo[ix], ix], "cons": cons[ix],
                                 "cons_lpo": cons_lpo[ix]}))  # fmt: skip
    R = pd.concat(out, ignore_index=True)
    R["dkbin"] = pd.cut(R.dk, KP_EDGES, labels=KP_LABELS)
    return R


def state(c: pd.Series) -> np.ndarray:
    """Residue state of a consensus G: ordered (< ``KP_ORD``), disordered (>= ``KP_DIS``)
    or intermediate."""
    return np.where(
        c < KP_ORD, "ordered", np.where(c >= KP_DIS, "disordered", "intermediate")
    )


def summarise_kp(R: pd.DataFrame) -> pd.DataFrame:
    """Median dZ and dG per Delta-k bin and residue state, for the consensus with and
    without the pair (:func:`kpaired_lpo`)."""
    rows = []
    has_lpo = R.cons_lpo.notna()
    variants = {
        "all pairs, consensus incl. pair (Fig. 3b)": (R, state(R.cons)),
        "same residues, consensus incl. pair": (R[has_lpo], state(R.cons[has_lpo])),
        "same residues, leave-pair-out consensus": (
            R[has_lpo],
            state(R.cons_lpo[has_lpo]),
        ),
    }
    for name, (S, st) in variants.items():
        for s_ in ("ordered", "disordered"):
            sub = S[st == s_]
            for lab in KP_LABELS:
                b = sub[sub.dkbin == lab]
                rows.append({"variant": name, "state": s_, "dk_bin": lab, "n": len(b),
                             "dZ_median": b.dZ.median(), "dG_median": b.dG.median()})  # fmt: skip
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ plot
# Layout in millimetres (W_DOUBLE wide, placed at 1:1), 13 Dec 2026 (author review): three
# panels in one row, each with a statement title (sp.panel_title, as Fig. 1) and one row per
# tier as Fig. 1c, the tier markers and colours of Fig. 1c. c draws one trace per median-k
# class in the class colours of Fig. 3c (sp.K_CLASS_COLORS, few shifts dark) on the x axis of b.
EDGE = "#262626"  # marker edge, as Fig. 1c
AX_TOP, AX_H = 7.5, 27.0  # plot top (mm below the figure top) and height
AX_MM = {"a": (19.0, 36.0), "b": (63.0, 36.0), "c": (108.0, 36.0)}  # left, width (mm)
LETTER_X = {"a": 0.0, "b": 58.5, "c": 103.5}  # panel letters; titles 3.4 mm right
TITLES = {
    "a": "Not explained by fewer disordered residues",
    "b": "Chains deviate less from replicates",
    "c": "Stricter tiers deviate less at every shift count",
    "d": "Non-native states stand out among the chains that disagree",
}
# d, the second row: its letter and title ROW2_TOP below the figure top, then the region of
# fig3b_conditions.draw_flags_on (its one-line key, then the axes), whose axes run under b and c
ROW2_TOP = 47.0
D_TOP = ROW2_TOP + 3.5
D_X = AX_MM["b"][0] - fb.FLAGS_AX[0]
D_AX_W = AX_MM["c"][0] + AX_MM["c"][1] - AX_MM["b"][0]
FIG_H = D_TOP + fb.H_FLAGS  # figure height, mm
# c: one colour per median-k class, few shifts dark (the class colours of Fig. 3c, which pass
# the ordinal checks of the dataviz validator; the k scale at these classes' centres does not)
K_COLORS = dict(zip(K_LABELS, sp.K_CLASS_COLORS.values()))
MS = 5.0  # tier markers, pt
DY_A = 0.16  # a: measured r above the row, reweighted r below
CI_LW = 0.8


def _tier_rows(ax, labels: bool) -> None:
    """One row per tier, unfiltered at the top (tier names only with ``labels``)."""
    n = len(sp.TIERS)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks(range(n), sp.TIERS if labels else [])
    ax.tick_params(axis="y", length=0)


def _tier_dot(ax, x, lo, hi, y, tier) -> None:
    """The estimate ``x`` of ``tier`` at row ``y`` with its CI, in the tier's marker."""
    ax.plot(
        [lo, hi], [y, y], color=sp.INK_SOFT, lw=CI_LW, solid_capstyle="butt", zorder=2
    )
    ax.plot(x, y, ls="", marker=sp.TIER_MARKERS[tier], ms=MS,
            mfc=sp.TIER_COLORS[tier], mec=EDGE, mew=0.6, zorder=3)  # fmt: skip


def _panel_axes(fig, key: str):
    """The plot area of panel ``key`` with its letter and statement title."""
    left, w = AX_MM[key]
    ax = sp.axes_mm(fig, left, AX_TOP, w, AX_H)
    x = LETTER_X[key]
    sp.fig_label(fig, key, x, 0.0)
    sp.panel_title(fig, TITLES[key], x_mm=x + 3.4)
    return ax


def plot(S: pd.DataFrame, KT: pd.DataFrame, RF: pd.DataFrame, B: pd.DataFrame):
    """Supplementary Fig. S7: ``RF`` of :func:`fig3_residue_r`, ``S`` of
    :func:`summarise_loo` and ``KT`` of :func:`k_table`, scope "fig3", cumulative tiers;
    ``B`` of ``fig3b_conditions.boot_shares`` for d."""
    from matplotlib.lines import Line2D

    fig = sp.figure(sp.W_DOUBLE, FIG_H)
    # a: replicate r as measured (Fig. 1c) and reweighted to the unfiltered G distribution
    ax = _panel_axes(fig, "a")
    R = RF.set_index("tier").loc[sp.TIERS]
    for y, t in enumerate(sp.TIERS):
        r = R.loc[t]
        _tier_dot(ax, r.r, r.r_lo, r.r_hi, y - DY_A, t)
        ax.plot(r.r_varmatched_unfiltered, y + DY_A, ls="", marker="x",
                ms=MS - 1.2, mec=sp.INK, mew=0.9, zorder=3)  # fmt: skip
    _tier_rows(ax, labels=True)
    ax.set_xlim(0.6, 1.0)
    ax.set_xticks([0.6, 0.8, 1.0], ["0.6", "0.8", "1"])
    ax.set_xlabel("Agreement between replicates, $\\mathit{r}$")
    hand = [
        Line2D([], [], ls="", marker="o", ms=MS - 0.5, mfc=sp.TIER_COLORS["tolerant"],
               mec=EDGE, mew=0.6, label="as measured"),
        Line2D([], [], ls="", marker="x", ms=MS - 1.2, mec=sp.INK, mew=0.9,
               label="reweighted"),
    ]  # fmt: skip
    ax.legend(handles=hand, loc="lower left", handletextpad=0.1, borderaxespad=0.1,
              labelspacing=0.25, borderpad=0.1)  # fmt: skip
    # b: deviation of a chain from the consensus of its replicates, per cumulative tier
    ax = _panel_axes(fig, "b")
    D = S[(S["scope"] == "fig3") & (S["mode"] == "cumulative")].set_index("tier")
    for y, t in enumerate(sp.TIERS):
        d = D.loc[t]
        _tier_dot(ax, d.median_dev, d.median_dev_lo, d.median_dev_hi, y, t)
    _tier_rows(ax, labels=False)
    ax.set_xlim(0, 0.08)
    ax.set_xticks([0, 0.04, 0.08], ["0", "0.04", "0.08"])
    ax.set_xlabel("Median |ΔG| from replicates")
    # c: the same within each median-k class, one trace per class across the tiers
    ax = _panel_axes(fig, "c")
    K = KT[(KT["scope"] == "fig3") & (KT["mode"] == "cumulative")]
    for kb in K_LABELS:
        d = K[K.kbin == kb].set_index("tier").loc[sp.TIERS]
        ax.plot(d.median_dev, range(len(sp.TIERS)), color=K_COLORS[kb], lw=1.0, marker="o",
                ms=MS - 1.0, mfc=K_COLORS[kb], mec=EDGE, mew=0.5, label=kb, zorder=3)  # fmt: skip
    _tier_rows(ax, labels=False)
    ax.set_xlim(0, 0.08)
    ax.set_xticks([0, 0.04, 0.08], ["0", "0.04", "0.08"])
    ax.set_xlabel("Median |ΔG| from replicates")
    ax.legend(loc="upper left", title="Median $\\mathit{k}$", handlelength=1.4,
              handletextpad=0.3, labelspacing=0.15, borderaxespad=0.1, borderpad=0.1)  # fmt: skip
    # d: the properties of the chains that only the unfiltered tier keeps
    sp.fig_label(fig, "d", 0.0, ROW2_TOP)
    sp.panel_title(fig, TITLES["d"], x_mm=3.4, y_mm_from_top=ROW2_TOP)
    fb.draw_flags_on(fig, B, D_X, D_TOP, ax_w=D_AX_W)
    return fig


def main():
    """Compute every replicate statistic, write the S7 data files and draw S7."""
    sp.parse_args(sp.cli(__doc__))
    DATA_DIR = sp.out_dir(DATA_SUBDIR)
    df, _tier_ids = load()
    tier_labels = {t: sp.load_tier_scores(t, fields=("gscores",)) for t in sp.TIERS}
    L = loo_table(df, tier_labels)
    D = fr.Data()
    Lf = fr.loo_table(D)
    Lf["kbin"] = Lf["kbin"].map(dict(zip(fr.K_LABELS, K_LABELS)))
    defs = definitions(L, Lf)
    S = summarise_loo(defs)
    KT = k_table(defs)
    pairs = replicate_pairs(df, PAIR_CAP)
    RT, vm_meta = tier_r_table(pairs)
    RF, CS = fig3_residue_r(D)
    CS_all = cap_sensitivity(df)
    R = kpaired_lpo(df)
    KP = summarise_kp(R)
    CR = condition_r(D)
    B = fb.boot_shares(fb.flag_table(D, Lf))

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    L.drop(columns=[c for c in L.columns if c.startswith("dev_")]).to_csv(
        DATA_DIR / "S7_loo_chains_all_chains.csv", index=False
    )
    S.to_csv(DATA_DIR / "S7_loo_summary.csv", index=False)
    KT.to_csv(DATA_DIR / "S7_tier_by_k.csv", index=False)
    Lf.to_csv(DATA_DIR / "S7_loo_chains_fig3def.csv", index=False)
    RT.to_csv(DATA_DIR / "S7_residue_r_all_chains.csv", index=False)
    RF.to_csv(DATA_DIR / "S7_residue_r_fig3def.csv", index=False)
    CS.to_csv(DATA_DIR / "S7_cap_sensitivity_fig3def.csv", index=False)
    CS_all.to_csv(DATA_DIR / "S7_cap_sensitivity_all_chains.csv", index=False)
    KP.to_csv(DATA_DIR / "S7_kpaired_lpo.csv", index=False)
    CR.to_csv(DATA_DIR / "S7_condition_r.csv", index=False)
    summary = {
        "drawn": "the Fig. 1c definition (scope 'fig3'); the all-chains definition "
        "(scope 'all_chains') is written to the data files only",
        "k_classes_panel_c": K_LABELS,
        "n_loo_chains_all_chains": int(len(L)),
        "n_loo_sequences_all_chains": int(L.sequence.nunique()),
        "n_residue_pairs_all_chains": int(len(pairs)),
        "n_pair_sequences_all_chains": int(len({p["sequence"] for p in pairs})),
        "variance_matching_all_chains_to_strict": vm_meta,
        "n_loo_chain_tier_rows_fig3def": int(len(Lf)),
        "n_loo_chains_fig3def": int(Lf.id.nunique()),
        "kpaired_lpo_residue_pairs": int(R.cons_lpo.notna().sum()),
        "kpaired_all_residue_pairs": int(len(R)),
        "condition_r": CR.round(4).to_dict("records"),
        "n_redeposition_pairs_excluded_nonbound": fr.n_redeposition_pairs(D),
    }
    (DATA_DIR / "S7_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False)
    )
    out = sp.save(plot(S, KT, RF, B), "S7")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(out)
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    print(S.round(4).to_string())
    print(KT.round(4).to_string())
    print(RT.round(4).to_string())
    print(RF.round(4).to_string())
    print(CS.round(4).to_string())
    print(CS_all.round(4).to_string())
    print(KP.round(4).to_string())
    print(CR.round(4).to_string())
    print(f"re-deposition pairs excluded (non-bound): {fr.n_redeposition_pairs(D)}")


if __name__ == "__main__":
    main()
