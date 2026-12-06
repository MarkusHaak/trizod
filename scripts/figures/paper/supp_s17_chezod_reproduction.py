#!/usr/bin/env python3
"""Supplementary Fig. S17 -- CheZOD reproduction: outcome categories and discrepancy sources.

Panels
  a  Per-entry Pearson r against mean absolute error (MAE) between TriZOD and the
     published CheZOD1325 Z-scores without LACS (CheZOD method; ``potenci-only``), with
     the four outcome regions of ``trizod.figures.chezod.classify``:
       agree         r >= 0.9 and MAE <= 1.0
       offset_shift  r >= 0.9 and MAE  > 1.0
       low_variance  r <  0.9 and MAE <= 0.8
       genuine       otherwise
  b  Outcome counts without LACS (CheZOD method) vs with LACS (released labels;
     ``both``: LACS + POTENCI/AIC).
  c  The genuine discrepancies (without LACS): mean Z difference
     (TriZOD - CheZOD) against MAE; filled when TriZOD's residual POTENCI/AIC offset
     is >= 2 sigma. The three entries CheZOD's own code scores without carbonyl
     shifts (``skipCO``) are labelled.
  d  Per-residue Z of BMRB 15506, the largest discrepancy: a near-constant upward
     shift. CheZOD's code omits this entry's carbonyl shifts (``skipCO``); TriZOD
     scores them. (All three skipCO entries are CheZOD117 test chains.)

Inputs (read-only): CheZOD1325 published scores (``data/external/chezod/protein_nmr_1325``),
``trizod_potenci_only.json`` of the CheZOD reproduction run that ``style_paper.CHEZOD_VER``
names (``paper_config.Build.chezod_ver``, ``$TRIZOD_CHEZOD_VER``; the paper's run is the
release-code run of the build of record, ``data/<paper_config.RECORD_CHEZOD>``), and the release labels
of the selected build (bundle ``scores/unfiltered/scores.json``) for the released mode.
The per-entry statistics use the same helpers as ``scripts/validation/reproduce_chezod.py``.

Run: uv run --extra figures --with pyarrow python scripts/figures/paper/supp_s17_chezod_reproduction.py \
         --out-dir <draft>/Figures/paper
Outputs: <out-dir>/S17.pdf and <out-dir>/suppfigs_b_data/S17_per_entry.csv / S17_summary.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style_paper as sp

sys.path.insert(0, str(sp.REPO))
from trizod.figures.chezod import (
    OFFSET_DRIVEN_POTENCI_SIGMA,
    OFFSET_DRIVEN_SHIFT_Z,
    classify,
    load_chezod,  # make_numbers reads it as s17.load_chezod
    load_trizod,
    stats,
)

PO = sp.CHEZOD_VER / "trizod_potenci_only.json"
BOTH = sp.BUNDLE / "scores" / "unfiltered" / "scores.json"
SKIP_CO = ["15506", "15274", "15719"]
CATS = ["agree", "low_variance", "offset_shift", "genuine"]
CAT_LABEL = {
    "agree": "agree",
    "low_variance": "low variance",
    "offset_shift": "offset shift",
    "genuine": "genuine",
}
# In c and d, ink = TriZOD and grey = the published CheZOD Z-scores; the region labels of a
# are grey.
MARK_INK, LABEL_GREY = sp.MARK_INK, "#6E6E6E"
# same encoding as Fig. 2c: grey = without LACS (CheZOD method), black = released
MODES = {
    "potenci-only": ("Without LACS (CheZOD method)", sp.CAT["chezod1325"]),
    "both": ("With LACS (released labels)", MARK_INK),
}


def per_entry(chezod, trizod, mode):
    """One row per CheZOD1325 entry that ``trizod`` scores: Pearson r, MAE, mean shift
    and residues compared (``trizod.figures.chezod.stats``), the largest residual
    POTENCI/AIC offset (sigma) and the outcome category, labelled ``mode``."""
    rows = []
    for eid, cz in chezod.items():
        recs = trizod.get(eid)
        if not recs:
            continue
        s = stats(cz, recs)
        if s is None:
            continue
        rows.append(
            {
                "bmrb_id": eid,
                "mode": mode,
                "pearson": s["pearson"],
                "mae": s["mae"],
                "mean_shift": s["mean_shift"],
                "n": s["n"],
                "seq_match": s["seq_match"],
                "max_potenci_off_sigma": s["rec"]["off"],
                "category": classify(s["pearson"], s["mae"]),
            }
        )
    return pd.DataFrame(rows)


def profile(chezod, trizod, eid):
    """(CheZOD residue numbers, CheZOD Z, TriZOD Z) of the residues ``stats`` compares."""
    s = stats(chezod[eid], trizod[eid])
    return s["pos"], s["cz"], s["tz"]


def summarise(d_po: pd.DataFrame, d_bo: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """``(summary, genuine)``: the outcome counts and MAE quantiles without and with
    LACS, and the genuine discrepancies without LACS, largest MAE first."""
    summ = {}
    for name, d in (("potenci_only", d_po), ("both_2026_10", d_bo)):
        summ[name] = {
            "n": int(len(d)),
            "categories": {c: int((d.category == c).sum()) for c in CATS},
            "mae_median": round(float(d.mae.median()), 3),
            "mae_q3": round(float(d.mae.quantile(0.75)), 3),
            "mae_p95": round(float(np.percentile(d.mae, 95)), 3),
            "consistent_frac": round(float((d.category != "genuine").mean()), 3),
        }
    gen = d_po[d_po.category == "genuine"].sort_values("mae", ascending=False)
    summ["genuine_potenci_only"] = int(len(gen))
    summ["genuine_offset_driven"] = int(
        (
            (gen.mean_shift.abs() > OFFSET_DRIVEN_SHIFT_Z)
            | (gen.max_potenci_off_sigma >= OFFSET_DRIVEN_POTENCI_SIGMA)
        ).sum()
    )
    summ["genuine_top5"] = (
        gen.head(5)[["bmrb_id", "pearson", "mae", "mean_shift"]]
        .round(3)
        .to_dict("records")
    )
    return summ, gen


def _panel_outcomes(axa, d_po: pd.DataFrame) -> None:
    """Panel a: per-entry r against MAE without LACS, with the outcome regions."""
    axa.scatter(
        d_po.mae,
        d_po.pearson,
        s=3,
        lw=0,
        color=sp.CAT["chezod1325"],
        alpha=0.7,
        zorder=2,
    )
    axa.set_xscale("log")
    axa.set_xlim(0.008, 8)
    axa.set_ylim(-0.6, 1.16)
    kw = {"color": "#7a7a7a", "lw": 0.5, "ls": "--", "zorder": 1}
    axa.plot([0.008, 8], [0.9, 0.9], **kw)
    axa.plot([1.0, 1.0], [0.9, 1.16], **kw)
    axa.plot([0.8, 0.8], [-0.6, 0.9], **kw)
    lab = {"fontsize": sp.FS_SMALL, "color": LABEL_GREY}
    axa.text(0.011, 1.09, CAT_LABEL["agree"], ha="left", va="center", **lab)
    axa.text(7.5, 1.09, CAT_LABEL["offset_shift"], ha="right", va="center", **lab)
    axa.text(0.011, -0.5, CAT_LABEL["low_variance"], ha="left", va="center", **lab)
    axa.text(7.5, -0.5, CAT_LABEL["genuine"], ha="right", va="center", **lab)
    axa.set_xticks([0.01, 0.1, 1])
    axa.set_yticks([-0.5, 0, 0.5, 1.0], ["\N{MINUS SIGN}0.5", "0", "0.5", "1"])
    axa.set_xlabel("Mean absolute error per entry")
    axa.set_ylabel("Pearson $r$ per entry")


def _panel_counts(axb, d_po: pd.DataFrame, d_bo: pd.DataFrame) -> None:
    """Panel b: entries per outcome category, without and with LACS."""
    y = np.arange(len(CATS))
    h = 0.38
    for j, (d, mode) in enumerate(((d_po, "potenci-only"), (d_bo, "both"))):
        lab_, col = MODES[mode]
        cnt = [int((d.category == c).sum()) for c in CATS]
        bars = axb.barh(y + (j - 0.5) * h, cnt, height=h, color=col, lw=0, label=lab_)
        for bb, n in zip(bars, cnt):
            axb.text(
                bb.get_width() * 1.15,
                bb.get_y() + bb.get_height() / 2,
                f"{n:,}",
                va="center",
                ha="left",
                fontsize=sp.FS_SMALL,
            )
    axb.set_xscale("log")
    axb.set_xlim(5, 8000)
    axb.set_xticks([10, 100, 1000])
    axb.set_yticks(y)
    axb.set_yticklabels([CAT_LABEL[c] for c in CATS])
    axb.tick_params(axis="y", length=0)
    axb.invert_yaxis()
    axb.set_xlabel("CheZOD1325 entries")


def _panel_genuine(axc, gen: pd.DataFrame) -> None:
    """Panel c: the genuine discrepancies without LACS, mean Z difference against MAE."""
    drv = gen.max_potenci_off_sigma >= OFFSET_DRIVEN_POTENCI_SIGMA
    axc.scatter(gen.mae[~drv], gen.mean_shift[~drv], s=10, facecolor="white",
                edgecolor=MARK_INK, lw=0.7, label="Offset < 2σ")  # fmt: skip
    axc.scatter(gen.mae[drv], gen.mean_shift[drv], s=10, color=MARK_INK, lw=0,
                label="Offset ≥ 2σ")  # fmt: skip
    axc.axhline(0, color="#7a7a7a", lw=0.5, ls=":")
    for eid in SKIP_CO:
        r = gen[gen.bmrb_id == eid]
        if len(r):
            axc.annotate(
                eid,
                (r.mae.iloc[0], r.mean_shift.iloc[0]),
                xytext=(-3.5, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=sp.FS_SMALL,
            )
    axc.set_xlim(0, float(gen.mae.max()) * 1.12)
    axc.set_xticks([0, 2, 4])
    axc.set_xlabel("Mean absolute error per entry")
    axc.set_ylabel("Mean Z difference\n(TriZOD \N{MINUS SIGN} CheZOD)", linespacing=1.1)
    axc.legend(loc="lower right", borderaxespad=0.1, handletextpad=0.2)
    axc.set_title("Genuine discrepancies", fontsize=sp.FS_TICK, pad=2)


def _panel_profile(axd, chezod: dict, po: dict) -> None:
    """Panel d: per-residue Z of BMRB 15506 (TriZOD without LACS), the largest
    discrepancy."""
    pos, zc, zt = profile(chezod, po, "15506")
    axd.plot(pos, zc, color=sp.CAT["chezod1325"], lw=0.9, label="CheZOD")
    axd.plot(pos, zt, color=MARK_INK, lw=0.9, label="TriZOD")
    axd.set_xlabel("Residue (BMRB 15506)")
    axd.set_ylabel("Z-score")
    axd.legend(
        loc="lower left",
        borderaxespad=0.1,
        ncol=2,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.9,
    )
    shift = float(np.mean(zt - zc))
    axd.text(
        0.98,
        0.98,
        f"Mean difference {shift:+.2f}".replace("-", "\N{MINUS SIGN}"),
        transform=axd.transAxes,
        ha="right",
        va="top",
        fontsize=sp.FS_SMALL,
    )
    lo = min(np.nanmin(zc), np.nanmin(zt))
    axd.set_ylim(lo - 4, max(np.nanmax(zc), np.nanmax(zt)) + 2.5)
    axd.yaxis.set_major_locator(sp.mticker.MultipleLocator(5))  # integer ticks
    axd.set_title("Largest discrepancy", fontsize=sp.FS_TICK, pad=2)


def main():
    """Compare both TriZOD modes with CheZOD1325, draw S17 and write its data files."""
    sp.parse_args(sp.cli(__doc__))
    chezod = load_chezod(sp.CHEZOD_1325)
    po = load_trizod(PO)
    both = load_trizod(BOTH)
    d_po = per_entry(chezod, po, "potenci-only")
    d_bo = per_entry(chezod, both, f"both ({sp.RELEASE} release)")
    summ, gen = summarise(d_po, d_bo)

    # ---- figure
    # Layout in mm, derived from the 160 mm text width (W_DOUBLE; placed at 1:1). The
    # outcome categories are regions of panel a and rows of panel b, so they are labelled
    # in place and need no colour. One key at the top names the two modes, in the paper's
    # wording and with Fig. 2c's encoding: grey = TriZOD without LACS (CheZOD method;
    # a, b), black = with LACS (released labels; b). In c and d, ink = TriZOD and grey =
    # the published CheZOD Z-scores (the CheZOD1325 entity of style_paper.ENTITY).
    fig_w, fig_h = sp.W_DOUBLE, 58.0
    ax_top, ax_h = 10.0, 40.5
    boxes = {  # left, width (mm)
        "a": (11.0, 30.0),
        "b": (58.0, 22.0),
        "c": (93.5, 24.5),
        "d": (128.0, sp.W_DOUBLE - 3.0 - 128.0),
    }
    fig = sp.figure(fig_w, fig_h)
    axa, axb, axc, axd = (
        sp.axes_mm(fig, boxes[k][0], ax_top, boxes[k][1], ax_h) for k in "abcd"
    )
    _panel_outcomes(axa, d_po)
    _panel_counts(axb, d_po, d_bo)
    # the key for both modes, above a and b
    fig.legend(
        *axb.get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(boxes["a"][0] / fig_w, 1 - 5.2 / fig_h),
        ncol=2,
        handlelength=1.2,
        columnspacing=1.6,
        borderaxespad=0,
        borderpad=0,
        fontsize=sp.FS_TICK,
    )
    _panel_genuine(axc, gen)
    _panel_profile(axd, chezod, po)

    # panel letters, one baseline, left of each panel's y label
    for key, dx in (("a", 11.0), ("b", 16.5), ("c", 13.5), ("d", 10.0)):
        sp.fig_label(fig, key, boxes[key][0] - dx, 0.0)
    out = sp.save(fig, "S17")

    dd = sp.out_dir("suppfigs_b_data")
    dd.mkdir(exist_ok=True)
    pd.concat([d_po, d_bo]).to_csv(dd / "S17_per_entry.csv", index=False)
    (dd / "S17_summary.json").write_text(json.dumps(summ, indent=2))
    print(out)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
