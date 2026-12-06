#!/usr/bin/env python3
"""TriZOD vs rBMRB: one consolidated, re-computed number set for REPORT.md / PROPOSAL.md.

Reads the per-analysis outputs under $RBMRB_OUT/ (match,
coverage, deposited, lacs, panav, corrected; paths and release: rbmrb_common.py),
re-computes the headline numbers from the row-level tables where that is cheap, and
applies the corrections the one-off verifiers of 27 Nov 2026 asked for:

* coverage: overlap residues as a share of all scored residues (49.4 %, not 51 %), and
  disorder shares with post-dump chains removed (filter effect only);
* lacs-6: medians over the lists rBMRB actually *raised* (not over all nonzero ones),
  with the matched denominator;
* lacs-5: rBMRB-vs-PANAV N gap also on lists where rBMRB's N offset is nonzero;
* deposited: the representative-chain view next to the list-mean view.

LACS offsets: a list where TriZOD's LACS was not fitted (released 0.0, no re-run
value) is left out, as rBMRB's unfitted lists are (rbmrb_common.tz_lacs_fitted).

Run (code worktree root):
    uv run --with pyarrow --with scipy python scripts/rbmrb/synth_numbers.py
Output: $RBMRB_OUT/synth/numbers.json (also printed).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from rbmrb_common import BASE as B
from rbmrb_common import parse_args, tz_lacs_fitted

OUT = B / "synth"
WIN = {"CA": 4.0, "CB": 4.0, "C": 4.0, "N": 6.0, "H": 1.0}
ATOMS = list(WIN)


def J(p: str) -> dict:
    """The JSON file ``p`` under RBMRB_OUT."""
    return json.loads((B / p).read_text())


def pear(x, y) -> float:
    """Pearson r over the finite pairs."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[m], y[m])[0, 1])


def stats_d(x, y, a) -> dict:
    """y - x over finite pairs, plus Pearson r (all, in window)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    d = y - x
    w = (np.abs(x) <= WIN[a]) & (np.abs(y) <= WIN[a])
    return {
        "n": int(m.sum()),
        "r_all": round(pear(x, y), 4),
        "r_win": round(pear(x[w], y[w]), 4),
        "n_win": int(w.sum()),
        "median_d": round(float(np.median(d)), 4),
        "frac_abs_d_le_0.25": round(float(np.mean(np.abs(d) <= 0.25)), 4),
    }


def leave_out_unfitted(P: pd.DataFrame, L: pd.DataFrame) -> dict:
    """Set ``tz_<A>`` of ``P`` (pairs.parquet) to NaN where TriZOD's LACS was not fitted
    (rbmrb_common.tz_lacs_fitted: analyse_lacs.py writes NaN there already, and a second
    pass changes nothing) and count those lists per atom: a released 0.0 (``L``,
    match/lists.parquet) left as NaN."""
    by_key = L.set_index("key")
    out = {}
    for a in ATOMS:
        P[f"tz_{a}"] = tz_lacs_fitted(P, a)
        rel = P.key.map(by_key[f"tz_lacs_off_{a}_ppm"]).astype(float)
        out[a] = int(((rel == 0) & P[f"tz_{a}"].isna()).sum())
    return out


def n_correction(v2: pd.DataFrame) -> dict:
    """rBMRB's N correction on the matched lacs_v2 lists (lacs-6, corrected): rb add =
    -rb_sub; raised = add > 0 = rb_N < 0 (TriZOD sign). TriZOD's unfitted lists (NaN)
    are left out of its medians."""
    fitN = v2[v2.rb_N.notna()]
    raised = fitN[fitN.rb_N < 0]
    nonzero = fitN[fitN.rb_N != 0]
    rj = raised[raised.jar_N.notna()]
    return {
        "lists_with_N_fit": int(len(fitN)),
        "nonzero": int(len(nonzero)),
        "raised": int(len(raised)),
        "median_add_raised": round(float(np.median(-raised.rb_N)), 3),
        "median_add_all_nonzero(abs-signed)": round(float(np.median(-nonzero.rb_N)), 3),
        "median_tz_lacs_off_N_raised": round(float(np.median(raised.tz_N.dropna())), 3),
        "raised_with_jar_n": int(len(rj)),
        "median_tz_raised_with_jar": round(float(np.median(rj.tz_N.dropna())), 3),
        "median_jar_raised_with_jar": round(float(np.median(rj.jar_N)), 3),
    }


def share(df, mask) -> dict:
    """Chains, scored residues and the share of them with G >= 0.35 in ``df[mask]``."""
    g = df[mask]
    return {
        "n_chains": int(len(g)),
        "n_scored": int(g.n_sc.sum()),
        "frac_dis_ge035": round(float(g.n_dis.sum() / g.n_sc.sum()), 4),
    }


# ---------------------------------------------------------------------------- sections
def rbmrb_side(L: pd.DataFrame) -> dict:
    """rBMRB's key and entry counts and how many of its lists match TriZOD."""
    mt = L.match_status == "matched"
    return {
        "noref_keys": int(L.in_noref_v1.sum()),
        "noref_entries": int(L.loc[L.in_noref_v1, "entry_id"].nunique()),
        "v2_keys": int(L.in_lacs_v2.sum()),
        "v2_entries": int(L.loc[L.in_lacs_v2, "entry_id"].nunique()),
        "v2_entries_with_gt1_list": int(
            (L[L.in_lacs_v2].groupby("entry_id").size() > 1).sum()
        ),
        "matched_noref": int((mt & L.in_noref_v1).sum()),
        "matched_v2": int((mt & L.in_lacs_v2).sum()),
        "match_status_noref": L[L.in_noref_v1].match_status.value_counts().to_dict(),
        "match_status_v2": L[L.in_lacs_v2].match_status.value_counts().to_dict(),
    }


def coverage() -> tuple[dict, dict]:
    """The coverage numbers (overlap residues as a share of all scored residues) and the
    disorder shares of the chain groups (post-dump chains also removed)."""
    C = pd.read_parquet(B / "coverage/chain_coverage.parquet")
    cov = J("coverage/results.json")
    ov = cov["overlap"]
    tot = int(C.n_sc.sum())
    out = {
        "trizod_chains": int(len(C)),
        "chains_in_noref": int(C.in_rbmrb.sum()),
        "chains_in_v2": int(C.in_lacs_v2.sum()),
        "frac_chains_in_noref": round(float(C.in_rbmrb.mean()), 4),
        "frac_chains_in_v2": round(float(C.in_lacs_v2.mean()), 4),
        "ratio_trizod_chains_to_v2_chains": round(len(C) / int(C.in_lacs_v2.sum()), 2),
        "scored_residues_total": tot,
        "overlap_residues_noref": ov[
            "residues_with_rbmrb_noref_value_and_trizod_gscore"
        ],
        "overlap_residues_v2": ov[
            "residues_with_rbmrb_noref_value_and_trizod_gscore_v2"
        ],
        "frac_overlap_residues_noref_of_scored": round(
            ov["residues_with_rbmrb_noref_value_and_trizod_gscore"] / tot, 4
        ),
        "frac_overlap_residues_v2_of_scored": round(
            ov["residues_with_rbmrb_noref_value_and_trizod_gscore_v2"] / tot, 4
        ),
        "frac_scored_residues_on_noref_chains": round(
            float(C.loc[C.in_rbmrb, "n_sc"].sum() / tot), 4
        ),
        "first_reason_rbmrb_order": cov["trizod_chains"]["waterfall_first_reason"],
        "first_reason_filters_first": cov["trizod_chains"][
            "waterfall_first_reason_filters_first"
        ],
        "reproduction_pre_dump": cov["reproduction"]["confusion_pre_dump_lists"],
        "dump_bound": cov["dump_date"],
    }
    tr = C.split == "train"
    rank = {"unfiltered": 0, "tolerant": 1, "moderate": 2, "strict": 3}
    trk = C.train_tier.map(rank)
    dis = {
        "all": share(C, C.index == C.index),
        "in_noref": share(C, C.in_rbmrb),
        "in_v2": share(C, C.in_lacs_v2),
        "not_in_noref": share(C, ~C.in_rbmrb),
        "not_in_noref_pre_dump": share(C, ~C.in_rbmrb & ~C.after_dump),
        "after_dump": share(C, C.after_dump & ~C.in_rbmrb),
    }
    for t in ["moderate", "strict"]:
        s = tr & (trk >= rank[t])
        dis[f"train_{t}_in"] = share(C, s & C.in_rbmrb)
        dis[f"train_{t}_out"] = share(C, s & ~C.in_rbmrb)
        dis[f"train_{t}_out_pre_dump"] = share(C, s & ~C.in_rbmrb & ~C.after_dump)
    for r in ["denatured", "temp_out", "multi_entity", "ph_out", "solid_state"]:
        dis[f"first_reason={r}"] = share(C, C.coverage == r)
    out["coverage_categories"] = C.coverage.value_counts().to_dict()
    return out, dis


def deposited() -> dict:
    """The deposited-shift parity: list-mean and representative-chain views."""
    D = J("deposited/results.json")
    return {
        "listmean_5atoms": D["totals_5atoms"],
        "listmean_same_version_5atoms": D["same_version"]["5atoms"],
        "rep_chain_5atoms": D["totals_5atoms_chain_view"],
        "rep_chain_differ_lists": D["totals_5atoms_chain_view"][
            "lists_with_a_differing_cell"
        ],
        "HA": D["HA"],
        "proline": D["proline"],
        "5sd_rule": D["5sd_rule_on_trizod_values"],
        "panav_crosscheck": D["panav_raw_crosscheck"],
        "nonexact_by_cause": D["same_version"]["nonexact_cells_by_cause"],
        "drift_lists": D["same_version"]["drift_lists"],
    }


def lacs(L: pd.DataFrame) -> dict:
    """LACS offsets, rBMRB vs TriZOD, on the matched lacs_v2 lists, TriZOD's unfitted
    lists left out; the N table swap and N against both PANAV runs."""
    P = pd.read_parquet(B / "lacs/pairs.parquet")
    unfitted = leave_out_unfitted(P, L)
    v2 = P[(P.match_status == "matched") & P.in_lacs_v2]
    v1 = P[(P.match_status == "matched") & P.in_lacs_v1]
    out = {
        "n_lists_v2_matched": int(len(v2)),
        "tz_unfitted_lists_left_out(all pairs)": unfitted,
    }
    for a in ATOMS:
        out[a] = stats_d(v2[f"tz_{a}"], v2[f"rb_{a}"], a)
        nz = v2[(v2[f"rb_{a}"] != 0) & (v2[f"tz_{a}"] != 0)]
        out[a]["both_nonzero"] = stats_d(nz[f"tz_{a}"], nz[f"rb_{a}"], a)
        out[a]["rb_exact_zero_frac"] = round(float((v2[f"rb_{a}"] == 0).mean()), 4)
    # N: table swap on identical input
    nzr = v2[v2.rb_N.notna() & (v2.rb_N != 0)]
    out["N_rb_nonzero_minus_tz_release"] = round(
        float(np.nanmedian(nzr.rb_N - nzr.tz_N)), 4
    )
    out["N_rb_nonzero_minus_tzr_msb(table swapped)"] = {
        "median": round(float(np.nanmedian(nzr.rb_N - nzr.tzr_msb_N)), 4),
        "n": int((nzr.rb_N - nzr.tzr_msb_N).notna().sum()),
    }
    sm = v1[["ms_raw_N", "tzr_N", "tzr_msb_N"]].dropna()
    out["N_same_input_ms_minus_tzr"] = round(
        float(np.median(sm.ms_raw_N - sm.tzr_N)), 4
    )
    out["N_same_input_ms_minus_tzr_msb"] = round(
        float(np.median(sm.ms_raw_N - sm.tzr_msb_N)), 4
    )
    out["N_same_input_n"] = int(len(sm))
    out["N_correction_v2_matched"] = n_correction(v2)
    # N vs PANAV (window |.|<=6), lacs_v1 matched
    tri = {}
    for nm, col in [("tz_lacs", "tz_N"), ("rb_lacs", "rb_N")]:
        for pn, pc in [("jar", "jar_N"), ("makeshift_panav", "rbp_N")]:
            x = v1[[col, pc]].dropna()
            x = x[(x[col].abs() <= 6) & (x[pc].abs() <= 6)]
            tri[f"{nm}-{pn}"] = {
                "median": round(float(np.median(x[col] - x[pc])), 3),
                "n": int(len(x)),
            }
            if nm == "rb_lacs":
                y = x[x[col] != 0]
                tri[f"{nm}(nonzero)-{pn}"] = {
                    "median": round(float(np.median(y[col] - y[pc])), 3),
                    "n": int(len(y)),
                }
    out["N_vs_panav"] = tri
    return out


def panav() -> dict:
    """makeshift's PANAV against panav.jar and TriZOD, and its flags."""
    Q = pd.read_parquet(B / "panav/lists_panav.parquet")
    qm = Q[Q.match_status == "matched"]
    pan = {
        "n_lists_matched": int(len(qm)),
        "n_jar_matched": int((Q.jar_status == "jar_matched").sum()),
    }
    jm = Q[Q.jar_status == "jar_matched"]
    for a in ["CA", "CB", "C", "N"]:
        x, y = (
            jm[f"jar_add_{a}"].to_numpy(float),
            jm[f"rbmrb_panav_add_{a}_ppm"].to_numpy(float),
        )
        m = np.isfinite(x) & np.isfinite(y)
        ms_tz = stats_d(qm[f"tz_total_off_{a}_ppm"], -qm[f"rbmrb_panav_add_{a}_ppm"], a)
        pan[a] = {
            "ms_vs_jar_r": round(pear(x, y), 4),
            "ms_vs_jar_n": int(m.sum()),
            "ms_vs_jar_median_abs": round(float(np.median(np.abs(x[m] - y[m]))), 4),
            "ms_vs_jar_within_0.25": round(
                float(np.mean(np.abs(x[m] - y[m]) <= 0.25)), 4
            ),
            "ms_vs_tz_total": ms_tz,
            "ms_vs_tz_lacs_r_all": round(
                pear(qm[f"tz_lacs_off_{a}_ppm"], -qm[f"rbmrb_panav_add_{a}_ppm"]), 4
            ),
        }
    pr = J("panav/results.json")
    fl = pr["iii_flags"]["per_atom"]
    pan["flags"] = {
        a: {
            "n_flagged": fl[a]["n_flagged"],
            "flagged_residue_scored_by_trizod": round(
                fl[a]["flagged_residue_scored_by_trizod"], 4
            ),
            **(
                {
                    k: fl[a]["far_outlier_vs_flag"][k]
                    for k in ("n_a", "n_b", "n_both", "p_b_given_a", "p_a_given_b")
                }
                if "far_outlier_vs_flag" in fl[a]
                else {}
            ),
        }
        for a in ["CA", "CB", "C", "N", "H", "HA"]
    }
    return pan


def corrected(R: dict) -> None:
    """R["corrected_shifts_raw_identical"] (rBMRB - TriZOD corrected shifts) and
    R["gscore"] (the G-score sensitivity against TriZOD's own offsets)."""
    CR = J("corrected/results.json")
    A = CR["A_corrected_shifts"]
    R["corrected_shifts_raw_identical"] = {
        m: {
            a: {
                k: A[m][a]["raw_identical_pairs"][k]
                for k in ("n", "median", "mad", "rmsd")
            }
            for a in A[m]
            if isinstance(A[m][a], dict) and "raw_identical_pairs" in A[m][a]
        }
        for m in ("lacs", "panav")
    }
    G = CR["B_gscore_sensitivity"]
    keep = (
        "n_chains",
        "n_residues_both_scored",
        "absdG_median",
        "absdG_q90",
        "absdG_q99",
        "frac_class_changed_3class",
        "frac_disordered_flip_G0.35",
        "frac_disordered_ref",
        "frac_disordered_alt",
        "chain_meanG_pearson",
    )
    R["gscore"] = {
        s: {k: G["vs_ctrl_tz"][s]["all"].get(k) for k in keep} for s in G["vs_ctrl_tz"]
    }
    R["gscore"]["validation"] = G["validation_vs_released_gscores"]
    R["gscore"]["by_chain_disorder"] = G["by_chain_disorder"]


def main() -> None:
    parse_args(__doc__)
    OUT.mkdir(parents=True, exist_ok=True)
    R: dict = {}
    L = pd.read_parquet(B / "match/lists.parquet")
    R["rbmrb"] = rbmrb_side(L)
    R["coverage"], R["disorder"] = coverage()
    R["deposited"] = deposited()
    R["lacs"] = lacs(L)
    R["panav"] = panav()
    corrected(R)

    (OUT / "numbers.json").write_text(json.dumps(R, indent=1, default=str))
    print(json.dumps(R, indent=1, default=str))


if __name__ == "__main__":
    main()
