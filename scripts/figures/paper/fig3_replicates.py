"""Replicate analyses shared by Fig. 3b and Fig. 4a-c (and Supplementary Figs. S7, S10).

The BMRB holds many independent measurements of the same protein. A *replicate* of a
chain is another NON-BOUND chain with the identical sequence deposited in a DIFFERENT
BMRB entry. All analyses use only non-bound chains (``is_bound`` False), so a chain is
never compared with a measurement of a complex.

Identical-data re-depositions are not replicates (author decision N24, 19 Nov 2026): two
chains of identical sequence from different entries that repeat one measurement
(:func:`redeposition_pairs`, the one place that sets the rule) are treated like two chains
of one entry. They never form a pair, and neither is in the other's consensus. Every
replicate analysis of the paper uses this rule: the pair builders below, the paired
shift-count test (``fig2a_kpaired.py``; Supplementary Fig. S7 h, i), the replicate ceilings
(``supp_s7_replicates.replicate_pairs``, ``supp_s10_baselines``) and the replicate kappa
of the threshold framework. Seeded draws are unchanged: a re-deposition pair is dropped
from the drawn candidate order before a per-sequence cap counts it.

Labels are tier-specific: a chain counted at tier t carries the G-scores of
``scores/<tier>/scores.json`` for that tier (they differ from the unfiltered labels only
at tolerant, where offset rejection is per atom; checked and reported by
:func:`label_differences`). The "unfiltered labels" (``Data.G_unf``, ``Data.K_unf``) are
those of ``scores/unfiltered/scores.json``, NOT the release Parquet's ``gscores``: the
Parquet holds the labels of each chain's ``label_tier_source``, the tolerant labels for a
chain whose strictest tier is tolerant. Tiers are CUMULATIVE: a chain belongs to tier t
when it is scored at t, so it also belongs to every more permissive tier.

* :func:`loo_table` -- leave-one-entry-out deviation. For chain i at tier t, the
  per-residue consensus is the median of the unfiltered labels of its replicates from
  the other entries, its re-depositions left out (a fixed reference, identical for every
  tier); a residue is
  comparable when the chain's own tier-t label and at least two replicate values exist.
  Chains need >= 5 comparable residues; sequences need non-bound chains from >= 3
  entries. Per chain: mean |G - consensus| ("deviation"), flip rate of the binary call
  (disordered at G >= G_DIS), and
  the chain's median shift count k over comparable residues (unfiltered labels).
* :func:`pair_table` -- residue-level pairs of replicates for Pearson r / MAE. At each
  tier, candidate pairs (both chains in the tier, different entries, not a
  re-deposition) are taken in one seeded random order per sequence and capped at ``cap``
  pairs per sequence; a pair needs >= 10 co-scored residues.
* :func:`condition_pairs` -- the same pairs at the unfiltered tier, split into
  same-condition (|dpH| <= 0.2 and |dT| <= 2 K) and different-condition
  (|dpH| >= 1 or |dT| >= 10 K) pairs (differences of the stored values, rounded:
  ``style_paper.abs_diff``, so 6.8 vs 6.6 is 0.2 apart), each capped per sequence, with the pair's mean
  |dk| over co-scored residues for shift-count matching. Only chains whose own condition
  list DEPOSITS both pH and temperature take part (:func:`deposited_conditions`): the
  release fills a missing value with a default and does not flag it, so an imputed value
  could put a pair in the wrong class. An imputed value is treated like a missing one.
* :func:`study_condition_pairs` / :func:`boot_study_conditions` -- the condition pairs
  split by study (one study: a shared normalised citation title or DOI) and by research
  group (a shared depositor, ``_Entry_author``), with medians and ratios in the four cells
  (same / different conditions x within / across studies), shift-count matched, with
  sequence-bootstrap CIs: is the condition effect a study effect? (science review,
  ``reports/story/review/science.md``; macros \\condRatioWithinStudy etc.).
* :func:`one_factor_pairs` -- single-study pairs that differ in exactly one factor (pH or
  temperature), the example of Fig. 4c and the rows of Supplementary Table 14 (rule in
  the function's docstring; deposited values only).

Bootstrap confidence intervals resample SEQUENCES with replacement (``n_boot``
replicates, fixed seed), because pairs and chains of one sequence are not independent.

Run as a script (``--out-dir <draft>/Figures/paper``) it writes the single-study
one-factor pair table to ``<out-dir>/fig3_data/one_factor_pairs.csv``.
"""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_raw_scan as rs
import style_paper as sp

from trizod.dataset.release_info import K_MIN_RELIABLE
from trizod.offsets import off_sigma_col

SEED = 0
N_BOOT = 1000
MIN_LOO_RES = 5
MIN_PAIR_RES = 10
PAIR_CAP = 20
K_BINS = [0, 12, 17, 21]
K_LABELS = ["k ≤ 12", "k 12.5–17", "k 17.5–21"]
SAME = {"dph": 0.2, "dT": 2.0}
DIFF = {"dph": 1.0, "dT": 10.0}

# Single-study one-factor pairs (blueprint 6.5; Fig. 4c, Supplementary Table 14)
ONE_FACTOR = {
    "temperature": {"dT_min": 10.0, "dph_max": 0.2},  # |dT| >= 10 K, |dpH| <= 0.2
    "pH": {"dph_min": 1.0, "dT_max": 2.0},  # |dpH| >= 1, |dT| <= 2 K
}
ONE_FACTOR_MIN_RES = 50  # co-scored residues
IONIC_ATOL = 0.01  # M; "equal ionic strength" (deposited values agree within 0.01 M)
# a crossing residue: confidently disordered (G >= CROSS_HI) in one chain and not
# disordered (G < CROSS_LO, below the binary cut) in the other. The three-cut scheme of
# 17 Nov 2026 sets both from the shared cuts (style_paper.G_CONF / G_DIS); until then the
# band was G > 0.65 vs G < 0.35. (G_CONF vs G_ORD left 1 of 32 one-factor pairs ranked.)
CROSS_HI, CROSS_LO = sp.G_CONF, sp.G_DIS
# a residue counts in the ranking run only if both chains measured it with at least this
# many shifts (the release's reliability cut): a crossing where one chain has 1-2 shifts
# is missing data, not a switch. Until 3 Dec 2026 a pair ranked only if the rest of the
# chain agreed (median |dG| of non-crossing residues < 0.06), a constant set after
# inspecting the data; the LACS port moved the fold-switch pair across it (0.059 -> 0.063).
RANK_K_MIN = K_MIN_RELIABLE
RANK_DK_MAX = 2.0  # median shift counts k of the two chains differ by at most 2
ONE_FACTOR_CSV = "one_factor_pairs.csv"

# Identical-data re-depositions (audit report, "Replicate depositions"; adopted for every
# replicate analysis by author decision N24, 19 Nov 2026): two chains of identical sequence
# from different entries repeat ONE measurement when they share >= REDEP_MIN_SHARED backbone
# shifts (same seq_id and atom_id in trizod_shifts.parquet) and >= REDEP_FRAC of them agree
# within REDEP_TOL_PPM of the deposited value (val_ppm). See redeposition_pairs().
REDEP_TOL_PPM, REDEP_MIN_SHARED, REDEP_FRAC = 0.005, 20, 0.9
_REDEP_CACHE: dict = {}

COLUMNS = ["id", "entry_id", "st_id", "entity_name", "sequence", "is_bound", "gscores", "k",
           "ph", "temperature", "ionic_strength", "pressure_bar", "physical_state",
           "cosolvent_evidence", "sample_state_evidence", "membrane_mimetic",
           "membrane_mimetic_sample", "citation_title",
           "citation_doi", "bbshift_types_post",
           *[off_sigma_col(a) for a in sp.BACKBONE_ATOMS]]  # fmt: skip


class Data:
    """Parquet (non-bound subset kept separately) + per-tier labels and memberships.

    ``G_unf`` / ``K_unf``: the unfiltered-tier labels of the non-bound chains, from the
    bundle's ``scores/unfiltered/scores.json`` (every release chain is scored there)."""

    def __init__(self):
        df = sp.load_main(COLUMNS)
        self.df_all = df
        self.labels = {
            t: sp.load_tier_scores(t, fields=("gscores", "k")) for t in sp.TIERS
        }
        self.tier_ids = {t: set(self.labels[t]) for t in sp.TIERS}
        self.strictest = sp.strictest_tier(self.tier_ids)
        df["tier"] = df["id"].map(self.strictest)
        df["trank"] = df["tier"].map(sp.RANK)
        nb = df[~df["is_bound"].astype(bool)].reset_index(drop=True)
        self.nb = nb
        unf = self.labels["unfiltered"]
        missing = [i for i in nb["id"] if i not in unf]
        if missing:
            raise SystemExit(f"{len(missing)} release chains not in scores/unfiltered: {missing[:3]}")  # fmt: skip
        self.G_unf = {i: unf[i]["gscores"] for i in nb["id"]}
        self.K_unf = {i: unf[i]["k"] for i in nb["id"]}

    def g(self, tier: str, cid: str) -> np.ndarray:
        """The G-scores of chain ``cid`` at ``tier`` (that tier's ``scores.json``)."""
        return self.labels[tier][cid]["gscores"]

    @property
    def redep(self) -> frozenset:
        """Identical-data re-deposition pairs among the release chains
        (:func:`redeposition_pairs`, computed once per process)."""
        return redeposition_pairs(self.df_all)


# ---------------------------------------------------------------------- re-depositions
def redeposition_pairs(chains: pd.DataFrame | None = None, shifts=None) -> frozenset:
    """The identical-data re-depositions: unordered chain pairs ``frozenset({a, b})``.

    Two chains of ``chains`` (columns ``id``, ``entry_id``, ``sequence``; default: every
    chain of the release, bound or not) are a re-deposition when they have the identical
    sequence, come from different entries, share >= REDEP_MIN_SHARED backbone shifts (the
    same ``seq_id`` and ``atom_id`` in ``shifts``, the release ``trizod_shifts.parquet``;
    default ``style_paper.PQ_SHIFTS``; the first row of a duplicated position counts) and
    >= REDEP_FRAC of the shared shifts agree within REDEP_TOL_PPM (``val_ppm``). A chain
    without backbone shifts is never a re-deposition. The rule is pairwise; a caller keeps
    the pairs of its own chains. Cached per shifts file and chain set."""
    import pyarrow.parquet as pq

    shifts = Path(sp.PQ_SHIFTS if shifts is None else shifts).resolve()
    if chains is None:
        chains = sp.load_main(["id", "entry_id", "sequence"])
    ch = chains[["id", "entry_id", "sequence"]]
    ch = ch[ch.groupby("sequence")["entry_id"].transform("nunique") >= 2]
    key = (str(shifts), frozenset(ch["id"]))
    if key in _REDEP_CACHE:
        return _REDEP_CACHE[key]
    t = pq.read_table(
        shifts,
        columns=["id", "seq_id", "atom_id", "val_ppm", "is_backbone"],
        filters=[("is_backbone", "=", True), ("id", "in", sorted(key[1]))],
    ).to_pandas()
    t = t.drop_duplicates(["id", "seq_id", "atom_id"])
    atom = pd.factorize(t["atom_id"])[0].astype(np.int64)
    pos = t["seq_id"].to_numpy(np.int64) * (atom.max() + 1 if len(atom) else 1) + atom
    sh = {
        i: (pos[ix], t["val_ppm"].to_numpy(float)[ix])
        for i, ix in t.groupby("id", sort=False).indices.items()
    }
    out = set()
    for _seq, g in ch.groupby("sequence", sort=False):
        ids = [i for i in g["id"] if i in sh]
        if len(ids) < 2:
            continue
        ent = dict(zip(g["id"], g["entry_id"]))
        cols = np.unique(np.concatenate([sh[i][0] for i in ids]))
        P = np.zeros((len(ids), len(cols)), bool)
        V = np.full((len(ids), len(cols)), np.nan)
        for r, i in enumerate(ids):
            c = np.searchsorted(cols, sh[i][0])
            P[r, c] = True
            V[r, c] = sh[i][1]
        for r in range(len(ids) - 1):
            S = P[r] & P[r + 1 :]
            with np.errstate(invalid="ignore"):
                A = S & (np.abs(V[r] - V[r + 1 :]) <= REDEP_TOL_PPM)
            n_s, n_a = S.sum(1), A.sum(1)
            for q in np.flatnonzero(n_s >= REDEP_MIN_SHARED):
                o = ids[r + 1 + q]
                if ent[ids[r]] != ent[o] and n_a[q] / n_s[q] >= REDEP_FRAC:
                    out.add(frozenset((ids[r], o)))
    _REDEP_CACHE[key] = frozenset(out)
    return _REDEP_CACHE[key]


def n_redeposition_pairs(D: Data) -> int:
    """Re-deposition pairs among the non-bound chains (the candidate replicate pairs that
    the rule removes; ``\\nRedepositPairsFig``)."""
    nb = set(D.nb["id"])
    return sum(1 for p in D.redep if p <= nb)


def label_differences(D: Data) -> dict:
    """Chains whose tier label differs from the unfiltered label, per tier."""
    out = {}
    for t in sp.TIERS:
        n_diff = 0
        for cid, rec in D.labels[t].items():
            a = rec["gscores"]
            b = D.labels["unfiltered"][cid]["gscores"]
            if (
                a.shape != b.shape
                or not np.array_equal(np.isnan(a), np.isnan(b))
                or not np.allclose(a[np.isfinite(a)], b[np.isfinite(b)], atol=1e-9)
            ):
                n_diff += 1
        out[t] = n_diff
    return out


# ---------------------------------------------------------------------------- LOO table
def loo_table(D: Data) -> pd.DataFrame:
    """Leave-one-entry-out deviation, one row per chain and cumulative tier (module
    docstring): ``dev`` (mean |G - consensus|), ``flip`` (binary-call flip rate at
    G_DIS), ``n_res`` (comparable residues), ``medk`` (median k, unfiltered labels) and
    its ``kbin`` (``K_LABELS``)."""
    nb = D.nb
    redep = D.redep
    rows = []
    for seq, g in nb.groupby("sequence", sort=False):
        if g["entry_id"].nunique() < 3:
            continue
        ids = list(g["id"])
        ents = list(g["entry_id"])
        Gm = np.vstack([D.G_unf[i] for i in ids])
        for j, cid in enumerate(ids):
            # replicates: other entries, without the chain's own re-depositions
            others = Gm[[e != ents[j] and frozenset((cid, o)) not in redep
                         for o, e in zip(ids, ents)]]  # fmt: skip
            if others.shape[0] < 2:
                continue
            with np.errstate(all="ignore"):
                n_ok = np.isfinite(others).sum(0)
                cons = np.nanmedian(others, axis=0)
            base = n_ok >= 2
            k_unf = D.K_unf[cid]
            own_unf = D.G_unf[cid]
            m_unf = base & np.isfinite(own_unf)
            medk = float(np.nanmedian(k_unf[m_unf])) if m_unf.sum() else np.nan
            for t in sp.TIERS:
                if cid not in D.tier_ids[t]:
                    continue
                own = D.g(t, cid)
                m = base & np.isfinite(own)
                if m.sum() < MIN_LOO_RES:
                    continue
                d = np.abs(own[m] - cons[m])
                rows.append(
                    {
                        "id": cid,
                        "sequence": seq,
                        "entry_id": ents[j],
                        "tier": t,  # cumulative membership (chain scored at t)
                        "strictest": D.strictest[cid],
                        "dev": float(d.mean()),
                        "flip": float(
                            np.mean((own[m] >= sp.G_DIS) != (cons[m] >= sp.G_DIS))
                        ),
                        "n_res": int(m.sum()),
                        "medk": medk,
                    }
                )
    L = pd.DataFrame(rows)
    L["kbin"] = pd.cut(L["medk"], K_BINS, labels=K_LABELS)
    return L


def boot_median_by_seq(
    sub: pd.DataFrame, col: str = "dev", n_boot: int = N_BOOT, seed: int = SEED
):
    """Median of ``col`` with a 95 % CI from resampling sequences."""
    if sub.empty:
        return np.nan, np.nan, np.nan
    groups = [v[col].to_numpy() for _, v in sub.groupby("sequence", sort=False)]
    rng = np.random.default_rng(seed)
    meds = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        meds[b] = np.median(np.concatenate([groups[i] for i in pick]))
    return (
        float(sub[col].median()),
        float(np.percentile(meds, 2.5)),
        float(np.percentile(meds, 97.5)),
    )


def boot_mean_by_seq(
    sub: pd.DataFrame, col: str, n_boot: int = N_BOOT, seed: int = SEED
):
    """Mean of ``col`` with a 95 % CI from resampling sequences (the pooled mean of the
    resampled sequences' rows)."""
    if sub.empty:
        return np.nan, np.nan, np.nan
    agg = sub.groupby("sequence", sort=False)[col].agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(agg), (n_boot, len(agg)))
    s = agg[pick, 0].sum(1) / agg[pick, 1].sum(1)
    return (
        float(sub[col].mean()),
        float(np.percentile(s, 2.5)),
        float(np.percentile(s, 97.5)),
    )


def summarise_loo(L: pd.DataFrame) -> pd.DataFrame:
    """Per tier and k bin ("all" first) of the :func:`loo_table` ``L``: the median
    deviation, the share of chains deviating by > 0.1 and the flip rate, each with its
    sequence-bootstrap 95 % CI."""
    out = []
    for t in sp.TIERS:
        for kb in [None, *K_LABELS]:
            sub = L[L["tier"] == t]
            if kb is not None:
                sub = sub[sub["kbin"] == kb]
            med, lo, hi = boot_median_by_seq(sub)
            gt, gt_lo, gt_hi = boot_mean_by_seq(
                sub.assign(gt=(sub["dev"] > 0.1).astype(float)), "gt"
            )
            fl, fl_lo, fl_hi = boot_mean_by_seq(sub, "flip")
            out.append(
                {
                    "tier": t,
                    "kbin": kb or "all",
                    "n_chains": int(len(sub)),
                    "n_sequences": int(sub["sequence"].nunique()),
                    "median_dev": med,
                    "median_dev_lo": lo,
                    "median_dev_hi": hi,
                    "share_dev_gt_0.1": gt,
                    "share_dev_gt_0.1_lo": gt_lo,
                    "share_dev_gt_0.1_hi": gt_hi,
                    "flip": fl,
                    "flip_lo": fl_lo,
                    "flip_hi": fl_hi,
                }
            )
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- pairs
def _seq_pairs(g: pd.DataFrame, rng: random.Random, redep=frozenset()) -> list:
    """Candidate pairs of one sequence (different entries) in a seeded random order,
    without the re-deposition pairs in ``redep``. These are dropped AFTER the shuffle, so
    the random stream, and the order of every other pair, does not depend on them."""
    rows = g[["id", "entry_id"]].to_numpy().tolist()
    cand = [
        (a[0], b[0])
        for ia, a in enumerate(rows)
        for b in rows[ia + 1 :]
        if a[1] != b[1]
    ]
    rng.shuffle(cand)
    return [p for p in cand if frozenset(p) not in redep]


def condition_class(dph: float, dT: float) -> str | None:
    """'same' (|dpH| <= 0.2 and |dT| <= 2 K), 'different' (|dpH| >= 1 or |dT| >= 10 K) or
    None, for differences of stored values (``style_paper.abs_diff``: rounded, so 6.8 vs
    6.6 is 0.2 apart). NaN differences give None."""
    if not (np.isfinite(dph) and np.isfinite(dT)):
        return None
    if dph <= SAME["dph"] and dT <= SAME["dT"]:
        return "same"
    if dph >= DIFF["dph"] or dT >= DIFF["dT"]:
        return "different"
    return None


def iter_kpairs(
    nb: pd.DataFrame, redep=frozenset(), max_pairs: int = 30, seed: int = SEED
):
    """The replicate-pair sample of the paired shift-count test (Fig. 3b; Supplementary
    Fig. S7 h, i): per sequence of ``nb`` (non-bound chains with ``entry_id``, ``id``,
    ``gscores``, ``zscores``, ``k``; sequences in sorted order) with chains from >= 2
    entries, up to ``max_pairs`` of its chain pairs in one seeded draw (``random.Random
    (seed)``, shared over sequences); same-entry pairs and re-depositions (``redep``) are
    dropped after the draw, and pairs without a residue scored in both (G and Z).

    Yields ``(G, Z, K, cons, a, b, ix, hi, lo)``: the sequence's label matrices (rows =
    chains), the median G over its chains, the two row indices, the co-scored positions and,
    per position, the row with the higher and the lower shift count k (ties: ``a``)."""
    import itertools

    rng = random.Random(seed)
    for _seq, g in nb.groupby("sequence"):
        if g.entry_id.nunique() < 2:
            continue
        G = np.vstack([sp.arr(x) for x in g.gscores])
        Z = np.vstack([sp.arr(x) for x in g.zscores])
        K = np.vstack([sp.arr(x) for x in g.k])
        with np.errstate(all="ignore"):
            cons = np.nanmedian(G, axis=0)
        pairs = list(itertools.combinations(range(len(g)), 2))
        if len(pairs) > max_pairs:
            pairs = rng.sample(pairs, max_pairs)
        ent, cid = g.entry_id.values, g["id"].values
        for a, b in pairs:
            if ent[a] == ent[b] or frozenset((cid[a], cid[b])) in redep:
                continue
            m = ~np.isnan(G[a]) & ~np.isnan(G[b]) & ~np.isnan(Z[a]) & ~np.isnan(Z[b])
            if m.sum() == 0:
                continue
            hi = np.where(K[a] >= K[b], a, b)
            lo = np.where(K[a] >= K[b], b, a)
            yield G, Z, K, cons, a, b, np.where(m)[0], hi, lo


def _pair_stats(x: np.ndarray, y: np.ndarray) -> dict:
    """Sufficient statistics of one pair's co-scored G values ``x``, ``y`` (``STAT_COLS``),
    pooled over pairs by :func:`pooled`."""
    return {
        "n": x.size,
        "sx": x.sum(),
        "sy": y.sum(),
        "sxx": (x * x).sum(),
        "syy": (y * y).sum(),
        "sxy": (x * y).sum(),
        "sad": np.abs(x - y).sum(),
        "sflip": float(((x >= sp.G_DIS) != (y >= sp.G_DIS)).sum()),
    }


def pooled(S: np.ndarray, w: np.ndarray | None = None) -> dict:
    """Pooled residue-level r, MAE and flip from per-pair sufficient statistics.

    ``S`` columns: n, sx, sy, sxx, syy, sxy, sad, sflip. ``w`` are per-pair weights."""
    if w is None:
        w = np.ones(len(S))
    T = (S * w[:, None]).sum(0)
    n, sx, sy, sxx, syy, sxy, sad, sflip = T
    cov = sxy / n - (sx / n) * (sy / n)
    vx = sxx / n - (sx / n) ** 2
    vy = syy / n - (sy / n) ** 2
    return {"r": cov / np.sqrt(vx * vy), "mae": sad / n, "flip": sflip / n}


STAT_COLS = ["n", "sx", "sy", "sxx", "syy", "sxy", "sad", "sflip"]


def pair_table(D: Data, cap: int = PAIR_CAP) -> pd.DataFrame:
    """Residue-level replicate pairs per cumulative tier (tier labels for both chains);
    re-depositions are dropped before the cap."""
    nb = D.nb
    redep = D.redep
    rng = random.Random(SEED)
    rows = []
    for seq, g in nb.groupby("sequence", sort=True):
        if g["entry_id"].nunique() < 2:
            continue
        cand = _seq_pairs(g, rng, redep)
        for t in sp.TIERS:
            ids_t = D.tier_ids[t]
            taken = 0
            for a, b in cand:
                if taken >= cap:
                    break
                if a not in ids_t or b not in ids_t:
                    continue
                ga, gb = D.g(t, a), D.g(t, b)
                m = np.isfinite(ga) & np.isfinite(gb)
                if m.sum() < MIN_PAIR_RES:
                    continue
                taken += 1
                x, y = ga[m], gb[m]
                rows.append({"sequence": seq, "tier": t, "a": a, "b": b, **_pair_stats(x, y),
                             "pair_mean_absdg": float(np.abs(x - y).mean()),
                             "hist": np.histogram((x + y) / 2, bins=10, range=(0, 1))[0]})  # fmt: skip
    return pd.DataFrame(rows)


def boot_pooled(
    P: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED, weights=None
) -> dict:
    """Pooled r / MAE / flip with sequence-bootstrap 95 % CIs."""
    S = P[STAT_COLS].to_numpy(float)
    w = np.ones(len(P)) if weights is None else np.asarray(weights, float)
    est = pooled(S, w)
    seqs = P["sequence"].to_numpy()
    uniq, inv = np.unique(seqs, return_inverse=True)
    # per-sequence weighted sums
    SW = np.zeros((len(uniq), S.shape[1]))
    np.add.at(SW, inv, S * w[:, None])
    rng = np.random.default_rng(seed)
    bs = {"r": [], "mae": [], "flip": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        r_ = pooled(SW[pick])
        for k in bs:
            bs[k].append(r_[k])
    out = {
        "n_pairs": int(len(P)),
        "n_sequences": int(len(uniq)),
        "n_residues": int(S[:, 0].sum()),
    }
    for k in ("r", "mae", "flip"):
        out[k] = float(est[k])
        out[f"{k}_lo"] = float(np.percentile(bs[k], 2.5))
        out[f"{k}_hi"] = float(np.percentile(bs[k], 97.5))
    return out


def variance_matched_r(P: pd.DataFrame, ref: pd.DataFrame) -> float:
    """Pooled r after re-weighting pairs so the distribution of residue pair-mean G
    (10 bins) matches ``ref`` -- a check that a higher r is not just a wider G range."""
    h = np.vstack(P["hist"].to_numpy()).sum(0).astype(float)
    href = np.vstack(ref["hist"].to_numpy()).sum(0).astype(float)
    p, pref = h / h.sum(), href / href.sum()
    wbin = np.divide(pref, p, out=np.zeros_like(p), where=p > 0)
    # per-pair weight = mean of its residues' bin weights (pairs keep their residues together)
    H = np.vstack(P["hist"].to_numpy()).astype(float)
    w = (H * wbin).sum(1) / H.sum(1)
    return float(pooled(P[STAT_COLS].to_numpy(float), w)["r"])


def deposited_conditions(D: Data) -> pd.DataFrame:
    """Per non-bound chain (index ``id``): whether its own sample-condition list deposits
    pH, temperature and ionic strength (bool columns ``ph``, ``temperature``,
    ``ionic_strength``).

    The paper's one definition, ``paper_raw_scan.chain_deposited``: the chain's own
    condition list read with the pipeline's parser, so "not deposited" means exactly that
    the release holds a default (the same flags as Fig. 2a/b, Supplementary Fig. S4 and the
    \\n*NotDeposited* macros). Cached on ``D``."""
    if getattr(D, "_deposited", None) is None:
        nb = D.nb
        dep = rs.chain_deposited(nb["entry_id"], nb["st_id"])
        D._deposited = pd.DataFrame(
            {c: [d[c] for d in dep] for c in rs.DEPOSITED},
            index=pd.Index(nb["id"], name="id"),
        )
    return D._deposited


def condition_pairs(
    D: Data, cap: int = PAIR_CAP, deposited_only: bool = True
) -> pd.DataFrame:
    """Unfiltered-tier replicate pairs labelled same / different condition (others dropped).

    With ``deposited_only`` (the default, and the paper's definition since 12 Nov 2026) a
    pair is skipped, like a pair with a missing value, unless both chains deposit pH and
    temperature (:func:`deposited_conditions`). The candidate order and the seeded draw are
    those of the earlier definition, so ``deposited_only=False`` reproduces it exactly
    (re-depositions aside, which are dropped from the drawn order before the cap)."""
    nb = D.nb
    redep = D.redep
    rng = random.Random(SEED + 1)
    ph = dict(zip(nb["id"], nb["ph"]))
    T = dict(zip(nb["id"], nb["temperature"]))
    if deposited_only:
        dep = deposited_conditions(D)
        ok = dict(zip(dep.index, dep["ph"] & dep["temperature"]))
    rows = []
    for seq, g in nb.groupby("sequence", sort=True):
        if g["entry_id"].nunique() < 2:
            continue
        taken = {"same": 0, "different": 0}
        for a, b in _seq_pairs(g, rng, redep):
            if deposited_only and not (ok[a] and ok[b]):
                continue
            dph, dT = float(sp.abs_diff(ph[a], ph[b])), float(sp.abs_diff(T[a], T[b]))
            cond = condition_class(dph, dT)
            if cond is None:
                continue
            if taken[cond] >= cap:
                continue
            ga, gb = D.G_unf[a], D.G_unf[b]
            m = np.isfinite(ga) & np.isfinite(gb)
            if m.sum() < MIN_PAIR_RES:
                continue
            taken[cond] += 1
            x, y = ga[m], gb[m]
            dk = np.abs(D.K_unf[a][m] - D.K_unf[b][m])
            rows.append({"sequence": seq, "cond": cond, "a": a, "b": b, "dph": dph, "dT": dT,
                         "mean_absdk": float(np.nanmean(dk)), **_pair_stats(x, y),
                         "pair_mean_absdg": float(np.abs(x - y).mean())})  # fmt: skip
    return pd.DataFrame(rows)


DK_BINS = [0, 0.5, 1, 2, 4, 8, np.inf]


def dk_weights(C: pd.DataFrame) -> np.ndarray:
    """Weights that give the different-condition pairs the same-condition |dk| profile."""
    b = pd.cut(C["mean_absdk"], DK_BINS, right=False, labels=False)
    same = C["cond"] == "same"
    ps = pd.Series(b[same]).value_counts(normalize=True)
    pdf = pd.Series(b[~same]).value_counts(normalize=True)
    w = np.ones(len(C))
    ratio = (ps / pdf).reindex(range(len(DK_BINS) - 1)).fillna(0.0)
    w[~same.to_numpy()] = ratio.reindex(b[~same]).to_numpy()
    return w


def sequence_members(seqs: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """The unique sequences of ``seqs`` (sorted) and, per sequence, the row positions that
    carry it: the resampling units of a sequence bootstrap."""
    uniq, inv = np.unique(seqs, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    return uniq, members


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    """The value of ``x`` at which the cumulative weight ``w`` (in ``x`` order) reaches
    half the total."""
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def boot_conditions(
    C: pd.DataFrame, matched: bool, n_boot: int = N_BOOT, seed: int = SEED
) -> dict:
    """Per condition: median per-pair mean |dG|, pooled MAE and r, with sequence-bootstrap CIs.
    With ``matched`` the |dk| weights are recomputed inside every bootstrap replicate."""
    uniq, members = sequence_members(C["sequence"].to_numpy())

    def stats(idx):
        sub = C.iloc[idx].reset_index(drop=True)
        w = dk_weights(sub) if matched else np.ones(len(sub))
        res = {}
        for cond in ("same", "different"):
            m = (sub["cond"] == cond).to_numpy()
            if m.sum() == 0:
                res[cond] = {
                    "median_absdg": np.nan,
                    "mae": np.nan,
                    "r": np.nan,
                    "flip": np.nan,
                }
                continue
            pl = pooled(sub.loc[m, STAT_COLS].to_numpy(float), w[m])
            res[cond] = {
                "median_absdg": weighted_median(
                    sub.loc[m, "pair_mean_absdg"].to_numpy(), w[m]
                ),
                "mae": pl["mae"],
                "r": pl["r"],
                "flip": pl["flip"],
            }
        return res

    est = stats(np.arange(len(C)))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        bs.append(stats(np.concatenate([members[i] for i in pick])))
    out = {}
    for cond in ("same", "different"):
        sub = C[C["cond"] == cond]
        d = {"n_pairs": int(len(sub)), "n_sequences": int(sub["sequence"].nunique())}
        for k in ("median_absdg", "mae", "r", "flip"):
            v = np.array([b[cond][k] for b in bs])
            d[k] = float(est[cond][k])
            d[f"{k}_lo"] = float(np.nanpercentile(v, 2.5))
            d[f"{k}_hi"] = float(np.nanpercentile(v, 97.5))
        out[cond] = d
    ratio = np.array(
        [b["different"]["median_absdg"] / b["same"]["median_absdg"] for b in bs]
    )
    out["ratio_median_absdg"] = {
        "est": est["different"]["median_absdg"] / est["same"]["median_absdg"],
        "lo": float(np.nanpercentile(ratio, 2.5)),
        "hi": float(np.nanpercentile(ratio, 97.5)),
    }
    return out


# ---------------------------------------------------------------------------- studies
# Is the condition effect a study effect? (review, 12 Nov 2026). The pairs of
# condition_pairs() are split by whether the two entries come from ONE STUDY: the same
# normalised citation title (norm_title) or the same citation DOI (norm_doi). Two entries
# are from different studies when they can be compared on a key both carry and no key
# matches; a pair whose entries share no comparable key stays unclassified.
STUDY_CELLS = [(c, s) for c in ("same", "different") for s in ("within", "across")]
STUDY_CSV = "condition_pairs_by_study.csv"


def norm_doi(x) -> str | None:
    """Citation DOI for matching one study: lower case, resolver prefix dropped; None for
    a missing or placeholder value."""
    t = _blank(x).strip().casefold()
    t = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", t)
    return t if t.startswith("10.") else None


def study_relation(ta, tb, da, db) -> str | None:
    """'within' (a shared title or DOI), 'across' (comparable, nothing shared) or None."""
    if (ta is not None and ta == tb) or (da is not None and da == db):
        return "within"
    comparable = (ta is not None and tb is not None) or (
        da is not None and db is not None
    )
    return "across" if comparable else None


def study_condition_pairs(D: Data, C: pd.DataFrame | None = None) -> pd.DataFrame:
    """The condition pairs (``condition_pairs(D)`` unless ``C`` is given) with ``study``
    ('within' / 'across' / None, :func:`study_relation`) and ``shared_author`` (the two
    entries' depositor lists, ``_Entry_author``, share a person: family name + first
    initial). The pairs are exactly those of the condition comparison (Fig. 4a), so the
    four cells partition its same- and different-condition pairs."""
    C = condition_pairs(D) if C is None else C
    nb = D.nb
    title = dict(zip(nb["id"], nb["citation_title"].map(norm_title)))
    doi = dict(zip(nb["id"], nb["citation_doi"].map(norm_doi)))
    ent = dict(zip(nb["id"], nb["entry_id"].astype(str)))
    auth = rs.entry_authors({ent[i] for i in pd.concat([C["a"], C["b"]])})
    C = C.copy()
    C["study"] = [
        study_relation(title[a], title[b], doi[a], doi[b]) for a, b in zip(C.a, C.b)
    ]
    C["shared_author"] = [
        bool(auth[ent[a]] & auth[ent[b]]) if auth[ent[a]] and auth[ent[b]] else np.nan
        for a, b in zip(C.a, C.b)
    ]
    return C


def _ref_weights(sub: pd.DataFrame, cells: dict, ref: np.ndarray) -> np.ndarray:
    """Per-pair weights that give every cell (``cells``: name -> boolean mask) the |dk|
    bin profile of the reference pairs ``ref`` (boolean mask), as :func:`dk_weights`
    does for the different-condition pairs."""
    b = pd.cut(sub["mean_absdk"], DK_BINS, right=False, labels=False).to_numpy()
    nb_ = len(DK_BINS) - 1
    pr = np.bincount(b[ref], minlength=nb_) / max(ref.sum(), 1)
    w = np.zeros(len(sub))
    for m in cells.values():
        if not m.any():
            continue
        pc = np.bincount(b[m], minlength=nb_) / m.sum()
        ratio = np.divide(pr, pc, out=np.zeros(nb_), where=pc > 0)
        w[m] = ratio[b[m]]
    return w


def boot_study_conditions(
    C: pd.DataFrame,
    matched: str | None = "same",
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> dict:
    """Median per-pair mean |dG| in the four cells (same / different conditions x within /
    across studies) and their ratios, with sequence-bootstrap 95 % CIs.

    ``C``: :func:`study_condition_pairs` (unclassified pairs are dropped). ``matched``
    selects the shift-count reference that every cell is re-weighted to (recomputed in each
    bootstrap replicate): "same" -- all same-condition pairs (the reference of the main
    condition comparison, ``boot_conditions(matched=True)``); "same_within" -- the
    same-condition pairs within one study; "class" -- every ratio on its own reference,
    the rule of the main comparison (the first group re-weighted to the |dk| profile of
    the second, which keeps weight 1): ``cond_within`` and ``cond_across`` match each
    class's different-condition pairs to its own same-condition pairs, ``study_same`` the
    across-study same-condition pairs to the within-study ones and ``study_diff`` the
    across-study different-condition pairs to the within-study same-condition profile, the
    profile of the re-weighted within-study different-condition pairs (the cell medians
    are those of ``cond_within`` and ``cond_across``, so each ratio is that of its two
    cells; the same-condition cells keep weight 1); None -- no re-weighting. Ratios:
    ``cond_within`` = different / same within studies, ``cond_across`` = the same across
    studies, ``study_same`` = across / within at the same conditions, ``study_diff`` =
    across / within at different conditions, ``interaction`` = cond_across / cond_within,
    ``cond_pooled`` = different / same over both classes (cells re-weighted, pooled with
    their pair counts)."""
    n_all = len(C)
    C = C[C["study"].notna()].reset_index(drop=True)
    uniq, members = sequence_members(C["sequence"].to_numpy())

    def stats(idx):
        sub = C.iloc[idx].reset_index(drop=True)
        cond, study = sub["cond"].to_numpy(), sub["study"].to_numpy()
        cells = {cs: (cond == cs[0]) & (study == cs[1]) for cs in STUDY_CELLS}
        if matched is None:
            w = np.ones(len(sub))
        elif matched == "same":
            w = _ref_weights(sub, cells, cond == "same")
        elif matched == "same_within":
            w = _ref_weights(sub, cells, cells[("same", "within")])
        elif matched == "class":
            w = np.ones(len(sub))
            for s in ("within", "across"):
                ref = cells[("same", s)]
                w_s = _ref_weights(sub, {"d": cells[("different", s)]}, ref)
                w[cells[("different", s)]] = w_s[cells[("different", s)]]
            w_a = _ref_weights(
                sub, {"a": cells[("same", "across")]}, cells[("same", "within")]
            )
            w[cells[("same", "across")]] = w_a[cells[("same", "across")]]
        else:
            raise ValueError(matched)
        x = sub["pair_mean_absdg"].to_numpy()

        def wmed(m, ww):
            return (
                weighted_median(x[m], ww[m]) if m.any() and ww[m].sum() > 0 else np.nan
            )

        med = {cs: wmed(m, w) for cs, m in cells.items()}
        pooled_ = {}
        for c in ("same", "different"):
            m = cond == c
            pooled_[c] = weighted_median(x[m], w[m]) if w[m].sum() > 0 else np.nan

        def q(x, y):
            return x / y if np.isfinite(y) and y > 0 else np.nan

        r = {
            "cond_within": q(med[("different", "within")], med[("same", "within")]),
            "cond_across": q(med[("different", "across")], med[("same", "across")]),
            "study_same": q(med[("same", "across")], med[("same", "within")]),
            "study_diff": q(med[("different", "across")], med[("different", "within")]),
            "cond_pooled": q(pooled_["different"], pooled_["same"]),
        }
        if matched == "class":
            # study_same: the across-study same-condition pairs re-weighted to the
            # within-study profile (w); their cell is the reference of cond_across, weight 1
            sa, da = cells[("same", "across")], cells[("different", "across")]
            r["study_same"] = q(wmed(sa, w), med[("same", "within")])
            med[("same", "across")] = wmed(sa, np.ones(len(sub)))
            r["cond_across"] = q(med[("different", "across")], med[("same", "across")])
            # study_diff: the across-study different-condition pairs on the profile of the
            # re-weighted within-study ones (= the within-study same-condition profile)
            w_d = _ref_weights(sub, {"d": da}, cells[("same", "within")])
            r["study_diff"] = q(wmed(da, w_d), med[("different", "within")])
        r["interaction"] = q(r["cond_across"], r["cond_within"])
        return med, r

    est_m, est_r = stats(np.arange(len(C)))
    rng = np.random.default_rng(seed)
    bm, br = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        m_, r_ = stats(np.concatenate([members[i] for i in pick]))
        bm.append(m_)
        br.append(r_)
    out = {"cells": {}, "ratios": {}, "matched": matched}
    for cs in STUDY_CELLS:
        sub = C[(C["cond"] == cs[0]) & (C["study"] == cs[1])]
        v = np.array([b[cs] for b in bm])
        out["cells"][cs] = {
            "n_pairs": int(len(sub)),
            "n_sequences": int(sub["sequence"].nunique()),
            "median_absdg": float(est_m[cs]),
            "lo": float(np.nanpercentile(v, 2.5)),
            "hi": float(np.nanpercentile(v, 97.5)),
        }
    for k in est_r:
        v = np.array([b[k] for b in br])
        out["ratios"][k] = {
            "est": float(est_r[k]),
            "lo": float(np.nanpercentile(v, 2.5)),
            "hi": float(np.nanpercentile(v, 97.5)),
            "p_le_1": float(np.nanmean(v <= 1.0)),  # bootstrap share of ratios <= 1
        }
    out["n_unclassified"] = int(n_all - len(C))
    return out


# ---------------------------------------------------------------------------- one factor
_PLACEHOLDER_TITLE = re.compile(r"^(\.|\?|na|n/a|none|not available|to be published)?$")


def _blank(x) -> str:
    """A string field as text ('' for None / NaN)."""
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else str(x)


def norm_title(x) -> str | None:
    """Citation title for matching one study: case-folded, whitespace collapsed, a final
    period dropped; None for a missing or placeholder title (which cannot tie two
    entries to one study)."""
    t = re.sub(r"\s+", " ", _blank(x)).strip().rstrip(".").casefold()
    return None if _PLACEHOLDER_TITLE.fullmatch(t) else t


def _runs(mask: np.ndarray) -> list:
    """Inclusive (start, end) index runs of True in a boolean vector."""
    if not mask.any():
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def crossing_masks(ga: np.ndarray, gb: np.ndarray) -> tuple:
    """The residues that cross between two G-score profiles, per direction: ``(a, b)``,
    where ``a`` marks G >= CROSS_HI in chain a and G < CROSS_LO in chain b (``b`` the
    reverse). An unscored residue (NaN) crosses in neither. Every crossing residue, however
    many shifts it has: :func:`crossing_run` adds the shift-count gate of the ranking."""
    with np.errstate(invalid="ignore"):
        return (ga >= CROSS_HI) & (gb < CROSS_LO), (gb >= CROSS_HI) & (ga < CROSS_LO)


def crossing_run(
    ga: np.ndarray, gb: np.ndarray, ka: np.ndarray, kb: np.ndarray
) -> tuple:
    """Longest run of consecutive residues that cross between two G-score profiles
    (:func:`crossing_masks`), in the same direction throughout the run, counting only
    residues where both chains have at least RANK_K_MIN shifts (``ka``/``kb``; a sparse or
    unscored residue breaks the run). Returns ``(length, start, end, side)`` with 0-based
    inclusive positions and ``side`` the chain ('a' or 'b') that is disordered in the run;
    ``(0, -1, -1, '')`` when no residue crosses."""
    best = (0, -1, -1, "")
    with np.errstate(invalid="ignore"):
        ok = (np.asarray(ka, float) >= RANK_K_MIN) & (
            np.asarray(kb, float) >= RANK_K_MIN
        )
    cross_a, cross_b = crossing_masks(ga, gb)
    for side, m in (("a", cross_a & ok), ("b", cross_b & ok)):
        for s, e in _runs(m):
            if e - s + 1 > best[0]:
                best = (int(e - s + 1), int(s), int(e), side)
    return best


def ranks(run_len: int, medk_a: float, medk_b: float) -> bool:
    """Whether a one-factor pair ranks: a well-measured crossing run (:func:`crossing_run`
    with shift counts) and chains whose median shift counts differ by at most RANK_DK_MAX.
    How much the rest of the chain differs is reported, not used."""
    return bool(run_len >= 1 and abs(medk_a - medk_b) <= RANK_DK_MAX)


def one_factor_pairs(
    D: Data, out_csv: Path | str | None = None, deposited_only: bool = True
) -> pd.DataFrame:
    """Single-study replicate pairs that differ in exactly one factor (blueprint 6.5).

    1. Qualifying chains: non-bound; pH, temperature AND ionic strength deposited, not
       imputed (:func:`deposited_conditions`); no cosolvent evidence, no membrane mimetic, no
       solid-sample evidence; not measured at >= sp.HIGH_PRESSURE_BAR bar (a missing pressure
       counts as ambient).
    2. Qualifying pairs: identical sequence, one study (same normalised ``citation_title``,
       :func:`norm_title`), different entries, not a re-deposition
       (:func:`redeposition_pairs`), the same ``physical_state``, equal ionic
       strength (within IONIC_ATOL M), and exactly one factor changed:
       temperature pairs |dT| >= 10 K with |dpH| <= 0.2; pH pairs |dpH| >= 1 with |dT| <= 2 K.
       At least ONE_FACTOR_MIN_RES co-scored residues (unfiltered labels, ``Data.G_unf``).
       Every pair within a sequence and study counts (no cap); chain ``a`` has the lower
       value of the changed factor.
    3. Ranking: by the longest crossing run (:func:`crossing_run`: confidently disordered,
       G >= CROSS_HI = G_CONF, in one chain and not disordered, G < CROSS_LO = G_DIS, in the
       other; G > 0.65 vs G < 0.35 until 17 Nov 2026), counting only residues with at
       least RANK_K_MIN shifts in both chains. A pair ranks only if it has such a run and
       the chains' median shift counts k (over co-scored residues) differ by at most
       RANK_DK_MAX (:func:`ranks`). ``rest_median_absdg`` (median |dG| over the co-scored
       residues that do not cross) is reported, not used to rank (the rule it was used in
       until 3 Dec 2026: the comment at RANK_K_MIN). ``n_cross_residues`` counts every
       crossing residue, sparse ones included. Ties: lower rest-of-chain median |dG|, then
       the chain IDs.

    Returns one row per qualifying pair (``rank`` 1, 2, ... for ranked pairs, NaN
    otherwise), sorted by rank, then by run length and mean |dG|. ``mean_absdg`` is the
    per-pair mean |dG| over co-scored residues, the measure of the Fig. 4a condition
    comparison. Residue positions (``cross_start``/``cross_end``) are 1-based sequence
    positions. With ``out_csv`` the table is also written there (Supplementary Table 14
    data; the Fig. 4c selection is the row with rank 1). ``deposited_only=False`` drops the
    deposited-value requirement of rule 1 (a diagnostic, not the paper's definition)."""
    nb = D.nb.copy()
    if deposited_only:
        ok = deposited_conditions(D).all(axis=1).reindex(nb["id"]).to_numpy()
    else:
        ok = np.ones(len(nb), bool)
    # the perturbed rule without its state criterion: pairs must share the deposited state
    clean = ~sp.is_perturbed(nb, states=False).to_numpy()
    nb["_title"] = nb["citation_title"].map(norm_title)
    sel = nb[ok & clean & nb["_title"].notna().to_numpy()]
    redep = D.redep
    rows = []
    for (_seq, _t), g in sel.groupby(["sequence", "_title"], sort=True):
        if g["entry_id"].nunique() < 2:
            continue
        recs = g.to_dict("records")
        for i, r1 in enumerate(recs):
            for r2 in recs[i + 1 :]:
                if r1["entry_id"] == r2["entry_id"]:
                    continue
                if frozenset((r1["id"], r2["id"])) in redep:
                    continue
                if _blank(r1["physical_state"]) != _blank(r2["physical_state"]):
                    continue
                if not np.isclose(r1["ionic_strength"], r2["ionic_strength"], rtol=0, atol=IONIC_ATOL):  # fmt: skip
                    continue
                dph = float(sp.abs_diff(r1["ph"], r2["ph"]))
                dT = float(sp.abs_diff(r1["temperature"], r2["temperature"]))
                tf, pf = ONE_FACTOR["temperature"], ONE_FACTOR["pH"]
                if dT >= tf["dT_min"] and dph <= tf["dph_max"]:
                    factor, key = "temperature", "temperature"
                elif dph >= pf["dph_min"] and dT <= pf["dT_max"]:
                    factor, key = "pH", "ph"
                else:
                    continue
                ra, rb = (r1, r2) if r1[key] <= r2[key] else (r2, r1)
                ga, gb = D.G_unf[ra["id"]], D.G_unf[rb["id"]]
                m = np.isfinite(ga) & np.isfinite(gb)
                if m.sum() < ONE_FACTOR_MIN_RES:
                    continue
                rows.append(_one_factor_row(D, factor, ra, rb, ga, gb, m))
    P = _rank_one_factor_pairs(pd.DataFrame(rows))
    if out_csv is not None:
        _write_one_factor_csv(P, out_csv)
    return P


def _one_factor_row(
    D: Data, factor: str, ra: dict, rb: dict, ga: np.ndarray, gb: np.ndarray, m
) -> dict:
    """The table row of one qualifying pair (:func:`one_factor_pairs`): chain records
    ``ra`` (the lower value of ``factor``) and ``rb``, their unfiltered G-scores ``ga``,
    ``gb`` and the co-scored residues ``m``."""
    ad = np.abs(ga - gb)
    ka, kb = D.K_unf[ra["id"]], D.K_unf[rb["id"]]
    L, s, e, side = crossing_run(ga, gb, ka, kb)
    cross = np.logical_or(*crossing_masks(ga, gb))  # every crossing residue
    n_cross = int(cross.sum())
    rest = m & ~cross
    medk_a, medk_b = float(np.nanmedian(ka[m])), float(np.nanmedian(kb[m]))
    rest_med = float(np.median(ad[rest])) if rest.any() else np.nan
    return {
        "factor": factor, "a": ra["id"], "b": rb["id"],
        "entry_a": ra["entry_id"], "entry_b": rb["entry_id"],
        "entity_name": _blank(ra["entity_name"]), "length": len(ra["sequence"]),
        "temperature_a": float(sp.widen(ra["temperature"])), "temperature_b": float(sp.widen(rb["temperature"])),
        "ph_a": float(sp.widen(ra["ph"])), "ph_b": float(sp.widen(rb["ph"])),
        "ionic_strength_a": float(sp.widen(ra["ionic_strength"])), "ionic_strength_b": float(sp.widen(rb["ionic_strength"])),
        "physical_state": _blank(ra["physical_state"]),
        "n_coscored": int(m.sum()),
        "mean_absdg": float(ad[m].mean()), "median_absdg": float(np.median(ad[m])),
        "cross_run_len": L,
        "cross_start": s + 1 if L else np.nan, "cross_end": e + 1 if L else np.nan,
        "disordered_in": (ra["id"] if side == "a" else rb["id"]) if L else "",
        "n_cross_residues": n_cross, "rest_median_absdg": rest_med,
        "medk_a": medk_a, "medk_b": medk_b,
        "rankable": ranks(L, medk_a, medk_b),
        "citation_title": _blank(ra["citation_title"]),
        "citation_doi": _blank(ra["citation_doi"]),
        "sequence": ra["sequence"],
    }  # fmt: skip


def _rank_one_factor_pairs(P: pd.DataFrame) -> pd.DataFrame:
    """``P`` with ``rank`` first (rule 3 of :func:`one_factor_pairs`), sorted by rank,
    then by run length and mean |dG|; an empty table keeps the key columns."""
    if P.empty:
        P = pd.DataFrame(columns=["rank", "factor", "a", "b", "rankable"])
    else:
        rk = P[P["rankable"]].sort_values(
            ["cross_run_len", "rest_median_absdg", "a", "b"],
            ascending=[False, True, True, True],
        )
        P["rank"] = pd.Series(np.arange(1, len(rk) + 1), index=rk.index)
        P = P.sort_values(
            ["rank", "cross_run_len", "mean_absdg", "a", "b"],
            ascending=[True, False, False, True, True],
            na_position="last",
        ).reset_index(drop=True)
        P = P[["rank", *[c for c in P.columns if c != "rank"]]]
    return P


def _write_one_factor_csv(P: pd.DataFrame, out_csv: Path | str) -> None:
    """Supplementary Table 14 data: ``P`` rounded per column, with integer ranks and
    run positions."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rnd = {"temperature_a": 2, "temperature_b": 2, "ph_a": 2, "ph_b": 2,
           "ionic_strength_a": 4, "ionic_strength_b": 4, "mean_absdg": 4,
           "median_absdg": 4, "rest_median_absdg": 4, "medk_a": 1, "medk_b": 1}  # fmt: skip
    Q = P.round({c: n for c, n in rnd.items() if c in P.columns})
    for c in ("rank", "cross_start", "cross_end"):
        if c in Q.columns:
            Q[c] = Q[c].astype("Int64")
    Q.to_csv(out_csv, index=False)


def top_one_factor_pair(P: pd.DataFrame):
    """The ranked top pair of :func:`one_factor_pairs` (a row), or None when no pair ranks."""
    top = P[P["rank"] == 1]
    return None if top.empty else top.iloc[0]


def main(argv=None):
    # sp.parse_args checks the build, as for every generator
    a = sp.parse_args(sp.cli("Write the single-study one-factor pair table."), argv)
    P = one_factor_pairs(Data(), out_csv=a.out_dir / "fig3_data" / ONE_FACTOR_CSV)
    top = top_one_factor_pair(P)
    print(f"{len(P)} one-factor pairs ({(P.factor == 'temperature').sum()} temperature, "
          f"{(P.factor == 'pH').sum()} pH), {int(P.rankable.sum())} rank; top: "
          f"{None if top is None else (top.a, top.b, top.cross_run_len)}")  # fmt: skip


if __name__ == "__main__":
    main()
