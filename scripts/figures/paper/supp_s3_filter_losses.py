#!/usr/bin/env python3
"""Supplementary Fig. S3 -- per-criterion filter losses per tier (the build log).

Source: the four ``print_filter_losses()`` reports in the build log
(``style_paper.REBUILD_LOG``: ``$TRIZOD_REBUILD_LOG``, default
``data/interim/build/rebuild_2026-10.log``; one report per tier, in tier order). Every count is
a number of candidate records (entry x shift table x assembly x entity; 17,843 in the
snapshot). "filtered" counts the records a criterion removes; "unique" counts those that
no other criterion of the same stage would have removed.

Panels
  a  what happens to the 17,843 candidate records at each tier: removed before scoring,
     removed after scoring, scored (= the tier's chains);
  b  pre-scoring criteria (sample conditions, keywords, perturbing cosolvents, data
     completeness), one column per tier, shared linear x-axis. The cosolvent filter
     searches ~30 terms (synonyms, abbreviations, deuterated forms); panel b pools them
     into one row per cosolvent (``COSOLVENT_GROUPS``). The log counts each term on its
     own, and a record can match several terms of one cosolvent, so the pooled counts
     cannot be summed from the log: they are recomputed from the record-level filter
     masks (``cosolvent_group_counts``), and the per-term counts of that recomputation
     must equal the log's, or the script stops. Supplementary Table 3 keeps every term;
  c  post-scoring losses: atom types rejected for a residual offset beyond the tier's
     max-offset (tolerant drops the atom type only; moderate and strict drop the record)
     and the post-scoring completeness checks.

The recomputation rebuilds the tolerant, moderate and strict pre-filter frames from the
build's BmrbEntry pickles (``$TRIZOD_PKL_DIR``, default ``<root>/tmp/bmrb_entries``; read
only, never re-pickled) with ``trizod.trizod.create_peptide_dataframe`` and
``trizod.pipeline.prefilter_dataframe``, in a subprocess that never imports pyarrow
(about 10 min). A pickle written by other parsing code is re-parsed, in memory, from the
build's raw snapshot (``style_paper.RAW_BMRB``) after a check that the file is the one the
build parsed (``trizod.figures.build_entries``), so a parser change never blocks the
figure; the check against the log below still decides. The result is cached in
``<cache>/paper_figures/S3_cosolvent_groups.json``, keyed by the pipeline version, the
pickles, the parser, the filter code and the groups (``paper_config.keyed_json``).

Panel b lists every pre-scoring criterion of the log: a criterion that is neither in
``PRE_ROWS`` nor a keyword or cosolvent term stops the script, so a new filter cannot
vanish from the figure.

Run:  uv run --extra figures --with pyarrow python scripts/figures/paper/supp_s3_filter_losses.py \
          --out-dir <draft>/Figures/paper
Outputs: <out-dir>/S3.pdf, <out-dir>/suppfigs_a_data/S3_filter_losses.csv (every term of
the log) and S3_cosolvent_groups.csv (the pooled rows of panel b).
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import style_paper as sp  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from trizod.provenance import bmrb_parser_version  # noqa: E402

LOG = sp.REBUILD_LOG
TIERS = sp.TIERS

# ----------------------------------------------------------------------------------
# parser
# ----------------------------------------------------------------------------------
# a row: label, optional threshold ("[2.0, 12.0]", "[12 denied]", "[0, 400) bar"), counts
_ROW = re.compile(
    r"^(?P<label>\S.*?)\s*(?P<thr>\[[^\]\)]*[\]\)](?:[ \t]+[A-Za-z]+)?)?\s*:\s+(?P<a>\d+)\s+(?P<b>\d+)\s*$"
)
_TOT = r"\s*:\s*(\d+) of\s+(\d+) \(\s*([\d.]+) %\)"


def parse_blocks(text: str) -> list[dict]:
    """The four print_filter_losses() reports, each as {pre, rej, post, totals}.

    ``pre``/``post`` map a criterion label to (filtered, unique, threshold-or-None,
    section); ``rej`` maps a backbone atom to (rejected, unique).
    """
    starts = [
        m.start() for m in re.finditer(r"Pre-computation filtering results", text)
    ]
    blocks = []
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(text)
        chunk = text[s:e]
        end = chunk.find("final dataset entries")
        chunk = chunk[: chunk.find("\n", end) + 1]
        pre, rest = chunk.split("Rejected offsets stats", 1)
        rej, post = rest.split("Post-computation filtering results", 1)
        b = {"pre": OrderedDict(), "rej": OrderedDict(), "post": OrderedDict()}
        for name, part in (("pre", pre), ("rej", rej), ("post", post)):
            section = "criterium"
            for line in part.splitlines():
                st = line.strip()
                if st.endswith(("filtered   unique", "rejected   unique")):
                    section = st.split(":")[0].strip()
                    continue
                if st.startswith(("total filtered", "remaining")):
                    continue
                m = _ROW.match(st)
                if not m:
                    continue
                label = m.group("label").strip()
                if label.startswith(".*") and label.endswith(".*"):
                    label = label[2:-2]
                thr = m.group("thr")
                if name == "rej":
                    b[name][label] = (int(m.group("a")), int(m.group("b")))
                else:
                    if label == "paramagnetic":
                        section = "paramagnetic"
                    b[name][label] = (
                        int(m.group("a")),
                        int(m.group("b")),
                        thr,
                        section,
                    )
        for key, part, pat in (
            ("pre_total", pre, "total filtered"),
            ("post_total", post, "total filtered"),
            ("remaining", chunk, "remaining for scores computation"),
            ("final", chunk, "final dataset entries"),
        ):
            m = re.search(pat + _TOT, part)
            b[key] = (int(m.group(1)), int(m.group(2)), float(m.group(3)))
        blocks.append(b)
    if len(blocks) != 4:
        raise SystemExit(
            f"expected four print_filter_losses() reports, found {len(blocks)}"
        )
    return blocks


# ----------------------------------------------------------------------------------
# rows of panel b / c: (log label, section key, display label)
# ----------------------------------------------------------------------------------
PRE_ROWS = [
    (
        "Sample and method",
        [
            # the gate of a value the filters need (method, T, ionic strength, pH,
            # sequence, backbone-shift count): its own row since v0.4.3
            ("missing values", "Required value missing"),
            ("method (sub-)type", "Method subtype (solid-state veto)"),
            ("temperature", "Temperature"),
            ("ionic strength", "Ionic strength"),
            ("pH", "pH"),
            ("physical state", "Physical state (deny list)"),
            ("pressure", "Pressure"),
            ("membrane mimetic", "Membrane mimetic"),
            ("paramagnetic", "Paramagnetic component"),
        ],
    ),
    (
        "Keyword in the sample description",
        [
            ("denatur", "denatur"),
            ("unfold", "unfold"),
            ("misfold", "misfold"),
            ("bound", "bound"),
            ("in complex with", "in complex with"),
            ("complexed with", "complexed with"),
        ],
    ),
    # the perturbing-cosolvent rows are the pooled COSOLVENT_GROUPS (see below)
    (
        "Data completeness",
        [
            ("peptide length", "Chain length"),
            ("bb shift types", "Backbone shift types"),
            ("bb shift positions", "Backbone shift positions"),
            ("bb shift fraction", "Backbone shift fraction"),
            ("non-canonical frac", "Non-canonical residue fraction"),
            ("X fraction", "Unknown residue (X) fraction"),
        ],
    ),
]
# atom types of the offset rejection, in the order and with the names of the other figures
REJ_ATOMS = ["CA", "CB", "C", "N", "H", "HA", "HB"]
ATOM_LABEL = {
    "CA": "Cα",
    "CB": "Cβ",
    "C": "C′",
    "N": "N",
    "H": "HN",
    "HA": "Hα",
    "HB": "Hβ",
}

# One row per cosolvent in panel b: the filter's search terms (trizod.trizod.COSOLVENT_TOKENS,
# the keys of the build log) pooled by the chemical they name. A term the log reports that
# no group lists stops the script, so a new term cannot vanish from the figure silently.
COSOLVENT_GROUPS = [
    ("Guanidinium", ["guanidin", "GdmCl", "Gdn-Hcl"]),
    ("Urea", ["urea"]),
    ("TFE", ["TFE", "trifluoroethanol", "trifluoro ethanol"]),
    ("HFIP", ["HFIP", "hexafluoroisopropanol", "hexafluoro-2-propanol"]),
    ("DMSO", ["DMSO", "dimethyl sulfoxide", "dimethylsulfoxide"]),
    ("Methanol", ["methanol", "MeOH", "CD3OH", "CD3OD"]),
    ("Ethanol", ["ethanol", "EtOH"]),
    ("Acetonitrile", ["acetonitrile", "ACN", "CD3CN"]),
    ("Chloroform", ["chloroform", "CHCl3", "CDCl3"]),
    (
        "Isopropanol",
        [
            "isopropanol",
            "2-propanol",
            "isopropyl alcohol",
            "isoPrOH",
            "iPrOH",
            "i-PrOH",
            "IPA",
        ],
    ),
    ("1-Propanol", ["n-propanol", "1-propanol"]),
    ("Hexane", ["hexane"]),
    ("Pentane", ["pentane"]),
    ("Dioxane", ["dioxane"]),
]
GROUP_CACHE = sp.TMP / "paper_figures" / "S3_cosolvent_groups.json"
PKL_DIR = sp.PKL_DIR

# Runs in a fresh interpreter of the project environment (no pyarrow, no figures extra):
# rebuilds each tier's pre-filter frame exactly as trizod.trizod.run_scoring_pipeline does
# and counts, per search term and per group, the records that fail it ("filtered") and
# those that fail it and no other pre-scoring criterion ("unique"; print_filter_losses).
_GROUP_WORKER = r"""
import json, logging, sys, warnings
from pathlib import Path
import pandas as pd
logging.disable(logging.CRITICAL)
warnings.simplefilter("ignore")
from pandarallel import pandarallel
from trizod.dataset.withdrawn import load_withdrawn
from trizod.figures.build_entries import load_build_entries
from trizod.pipeline import prefilter_dataframe
from trizod.trizod import create_peptide_dataframe, filter_defaults

pkl_dir, raw_dir = Path(sys.argv[1]), Path(sys.argv[2])
job_fp, out_fp = sys.argv[3], sys.argv[4]
job = json.loads(Path(job_fp).read_text())
pandarallel.initialize(verbose=0, progress_bar=False)
# pickles of other parsing code are re-parsed from the build's raw snapshot, in memory
entries, reparsed = load_build_entries(pkl_dir, raw_dir, skip=set(load_withdrawn()))
if reparsed:
    print(f"  S3: re-parsed {len(reparsed)} entries pickled by other parsing code, "
          f"from {raw_dir}", file=sys.stderr, flush=True)
bmrb_entries = pd.DataFrame(
    [(e,) for e in entries.values()], index=list(entries), columns=["entry"]
)
out = {"n_entries": len(bmrb_entries), "tiers": {}}
for tier in job["tiers"]:
    p = filter_defaults.loc[tier]
    df = create_peptide_dataframe(
        bmrb_entries,
        perturbing_cosolvents=list(p["perturbing-cosolvents"]),
        keywords=list(p["keywords-blacklist"]),
        return_default=bool(p["default-conditions"]),
        assume_si=bool(p["unit-assumptions"]),
        fix_outliers=bool(p["unit-corrections"]),
        keyword_search_scope=str(p["keyword-search-scope"]),
    )
    sels = prefilter_dataframe(
        df,
        method_whitelist=list(p["exp-method-whitelist"]),
        method_blacklist=list(p["exp-method-blacklist"]),
        temperature_range=list(p["temperature-range"]),
        ionic_strength_range=list(p["ionic-strength-range"]),
        pH_range=list(p["pH-range"]),
        peptide_length_range=(list(p["peptide-length-range"]) + [float("inf")])[:2],
        min_backbone_shift_types=int(p["min-backbone-shift-types"]),
        min_backbone_shift_positions=int(p["min-backbone-shift-positions"]),
        min_backbone_shift_fraction=float(p["min-backbone-shift-fraction"]),
        max_noncanonical_fraction=float(p["max-noncanonical-fraction"]),
        max_x_fraction=float(p["max-x-fraction"]),
        keywords=list(p["keywords-blacklist"]),
        perturbing_cosolvents=list(p["perturbing-cosolvents"]),
        exclude_paramagnetic=bool(p["exclude-paramagnetic"]),
        physical_state_blacklist=list(p["physical-state-blacklist"]),
        method_fallback=str(p["method-fallback"]),
        max_pressure_bar=float(p["max-pressure-bar"]),
        exclude_membrane_mimetic=bool(p["exclude-membrane-mimetic"]),
    )
    # sels_all: every criterion (the missing-value gate included) as a bool Series
    sels_cos, sels_all = sels[4], sels[6]
    fail = {k: (~v).to_numpy() for k, v in sels_all.items()}

    def counts(tokens):
        keys = [("cosolvent", t) for t in tokens if ("cosolvent", t) in fail]
        if not keys:
            return None
        f = fail[keys[0]].copy()
        for k in keys[1:]:
            f |= fail[k]
        other = f & False
        for k, v in fail.items():
            if k not in keys:
                other |= v
        return [int(f.sum()), int((f & ~other).sum())]

    out["tiers"][tier] = {
        "n_records": len(df),
        "terms": {k: counts([k]) for k in sels_cos},
        "groups": {lab: counts(keys) for lab, keys in job["groups"]},
    }
    print(f"  S3 cosolvent groups: {tier} done", file=sys.stderr, flush=True)
Path(out_fp).write_text(json.dumps(out))
"""


def cosolvent_group_counts(B: dict) -> dict:
    """``{tier: {group: (filtered, unique) | None}}`` for COSOLVENT_GROUPS, checked against the log.

    None means the tier applies no term of the group. Cached per pipeline version.
    """
    tiers = [t for t in TIERS if any(sec == "perturbing cosolvent"
                                     for *_x, sec in B[t]["pre"].values())]  # fmt: skip
    listed = {k for _lab, keys in COSOLVENT_GROUPS for k in keys}
    for t in tiers:
        terms = [k for k, v in B[t]["pre"].items() if v[3] == "perturbing cosolvent"]
        unknown = [k for k in terms if k not in listed]
        if unknown:
            raise SystemExit(
                f"cosolvent terms without a group in COSOLVENT_GROUPS: {unknown}"
            )

    def run():
        print(f"  S3: recomputing the pooled cosolvent counts from {PKL_DIR} (~10 min)")
        GROUP_CACHE.parent.mkdir(parents=True, exist_ok=True)
        job = GROUP_CACHE.with_suffix(".job.json")
        out = GROUP_CACHE.with_suffix(".out.json")
        code = GROUP_CACHE.with_suffix(".worker.py")
        job.write_text(json.dumps({"tiers": tiers, "groups": COSOLVENT_GROUPS}))
        code.write_text(_GROUP_WORKER)
        env = {k: v for k, v in os.environ.items() if k != "VIRTUAL_ENV"}
        subprocess.run(["uv", "run", "python", str(code), str(PKL_DIR), str(sp.RAW_BMRB),
                        str(job), str(out)], check=True, cwd=sp.REPO, env=env)  # fmt: skip
        res = json.loads(out.read_text())
        for f in (job, out, code):
            f.unlink()
        return res

    pkls = sorted(PKL_DIR.glob("*.pkl"))
    inputs = {
        "pipeline": sp.PIPELINE,
        "pickles": sp.pc.input_key(
            {p.name: [p.stat().st_size, int(p.stat().st_mtime)] for p in pkls}
        ),
        "filters": [
            sp.pc.file_sha256(sp.REPO / "trizod" / f)
            for f in ("trizod.py", "pipeline.py", "figures/build_entries.py")
        ],
        # stale pickles are re-parsed by this parser (trizod.figures.build_entries)
        "parser": bmrb_parser_version(),
        "code": sp.pc.code_digest(_GROUP_WORKER),
        "job": {"tiers": tiers, "groups": COSOLVENT_GROUPS},
    }
    res = sp.pc.keyed_json(GROUP_CACHE, inputs, run)
    # the recomputation must reproduce the build log term by term
    bad = []
    for t in tiers:
        r = res["tiers"][t]
        if r["n_records"] != B[t]["pre_total"][1]:
            bad.append((t, "records", r["n_records"], B[t]["pre_total"][1]))
        for k, v in B[t]["pre"].items():
            if v[3] == "perturbing cosolvent" and r["terms"].get(k) != [v[0], v[1]]:
                bad.append((t, k, r["terms"].get(k), [v[0], v[1]]))
    if bad:
        raise SystemExit(
            f"pooled cosolvent counts do not reproduce the build log: {bad[:5]} (the "
            f"pickles {PKL_DIR} and the log {LOG} are not one build)"
        )
    return {
        t: {lab: (None if t not in tiers or res["tiers"][t]["groups"][lab] is None
                  else tuple(res["tiers"][t]["groups"][lab]))
            for lab, _keys in COSOLVENT_GROUPS}
        for t in TIERS
    }  # fmt: skip


POST_ROWS = [
    ("bb shift types", "Backbone shift types"),
    ("bb shift positions", "Backbone shift positions"),
    ("bb shift fraction", "Backbone shift fraction"),
    ("error in computation", "Error in computation"),
    ("rejected due to any offset", "Chain dropped for an offset"),
]


FILT_GREY = "#D2D2D2"
LABEL_INK = "#222222"  # dark labels beside or over the bars


def fmt(n):
    """``n`` with thousands separators."""
    return f"{n:,}"


# extra space above every section heading but the first, in rows: a heading had only its
# own 2.2-mm row and ran into the rows and the rule around it (dataviz review 2026-12)
SECTION_PAD = 0.6


def row_positions(rows) -> tuple[np.ndarray, float]:
    """y of each row (top row highest) and the grid's height in rows."""
    y, out = 0.0, []
    for i, row in enumerate(rows):
        if row[0] == "section" and i > 0:
            y += SECTION_PAD
        out.append(y)
        y += 1.0
    return y - 1.0 - np.array(out), y


def _text_w(fig, txt: str, size: float) -> float:
    """Width of ``txt`` in mm at ``size`` pt."""
    t = fig.text(0, 0, txt, fontsize=size)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi / sp.MM
    t.remove()
    return w


def draw_grid(
    fig, rows, blocks_vals, x0_mm, y_top_mm, row_h, col_w, label_w, xmax, header=True
):
    """Small multiples: one axes per tier, rows = criteria. ``blocks_vals[t][label]``
    is (filtered, unique) or None when the criterion is not applied at that tier."""
    W, H = fig.get_size_inches() / sp.MM
    ys, units = row_positions(rows)
    n = units
    h = units * row_h
    ax_w = col_w - 4  # mm
    axes = []
    for j, t in enumerate(TIERS):
        left = x0_mm + label_w + j * col_w
        ax = fig.add_axes([left / W, (H - y_top_mm - h) / H, ax_w / W, h / H])
        axes.append(ax)
        for y, row in zip(ys, rows):
            kind, key = row[0], row[1]
            if kind == "section":
                continue
            v = blocks_vals[t].get(key)
            if v is None:
                ax.text(
                    0,
                    y,
                    "\N{EN DASH}",
                    va="center",
                    ha="left",
                    fontsize=sp.FS_SMALL,
                    color="#9A9A9A",
                )
                continue
            filt, uniq = v
            ax.barh(y, filt, height=0.72, color=FILT_GREY, lw=0)
            ax.barh(y, uniq, height=0.72, color=sp.TIER_COLORS[t], lw=0)
            txt = f"{fmt(filt)} ({fmt(uniq)})" if filt else "0"
            # labels are dark and sit right of the bar; a 6-pt label is taller than the
            # 1.6-mm bar, so a white label inside a dark bar lost its edges on the white
            # around it (dataviz review 2026-12). Only where the label would run past the
            # axis does it go inside, right-aligned, and only over the light grey part.
            w = _text_w(fig, txt, sp.FS_SMALL) / ax_w * xmax  # data units
            pad = xmax * 0.015
            # room right of the axis: the column gap, or the margin after the last column
            room = 3.5 if j < len(TIERS) - 1 else W - left - ax_w - 0.5  # mm
            outside_ok = filt + pad + w <= xmax * (1 + room / ax_w)
            inside_ok = filt - pad - w > uniq + pad
            if not outside_ok and not inside_ok:
                raise SystemExit(f"S3: no room for the label {txt!r} ({t}); raise xmax")
            inside = filt + pad + w > xmax * 1.02 and inside_ok
            x_txt, ha = (
                (filt - pad, "right") if inside else (filt + xmax * 0.015, "left")
            )
            ax.text(
                x_txt, y, txt, va="center", ha=ha, fontsize=sp.FS_SMALL, color=LABEL_INK
            )
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, n - 0.4)
        drawn = [blocks_vals[t].get(r[1]) for r in rows if r[0] != "section"]
        assert max(v[0] for v in drawn if v) <= xmax, (
            f"a bar of {t} runs past the axis (xmax {xmax:,})"
        )
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3, steps=[1, 2.5, 5, 10]))
        ax.tick_params(axis="x", labelsize=sp.FS_SMALL)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
        # section separators, in the space above each heading
        for i, (y, row) in enumerate(zip(ys, rows)):
            if row[0] == "section":
                dy = 0.5 + (SECTION_PAD / 2 if i else 0.0)
                ax.axhline(y + dy, color="#D0D0D0", lw=0.4, zorder=0)
        if header:
            ax.set_title(t, fontsize=sp.FS_BODY, color="black", pad=2)
    # row labels on the left of the first column
    ax0 = axes[0]
    for y, row in zip(ys, rows):
        if row[0] == "section":
            ax0.text(
                -label_w / (col_w - 4),
                y,
                row[2],
                transform=ax0.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=sp.FS_TICK,
                fontweight="bold",
            )
        else:
            ax0.text(
                -0.02,
                y,
                row[2],
                transform=ax0.get_yaxis_transform(),
                va="center",
                ha="right",
                fontsize=sp.FS_SMALL,
                style="italic" if row[3] else "normal",
            )
    return axes


def panel_rows(B: dict) -> tuple[list, list]:
    """The rows of panels b and c, ``(kind, key, label, italic)`` with kind "section" or
    "row": every pre-scoring criterion of the log in ``PRE_ROWS`` order (keywords the list
    lacks appended, cosolvents pooled), then the offset and completeness rows. Stops on a
    pre-scoring criterion that ``PRE_ROWS`` does not list."""
    in_log = {k for t in TIERS for k in B[t]["pre"]}
    listed = {k for _sec, items in PRE_ROWS for k, _lab in items}
    kw_sec = "Keyword in the sample description"
    extra, unknown = [], []
    for t in TIERS:
        for key, (_f, _u, _thr, sec) in B[t]["pre"].items():
            if sec == "keyword" and key not in listed and key not in extra:
                extra.append(key)
            elif sec not in ("keyword", "perturbing cosolvent") and key not in listed:
                unknown.append(key)
    if unknown:
        raise SystemExit(
            f"pre-scoring criteria of the log that PRE_ROWS does not list: "
            f"{sorted(set(unknown))} (add a row)"
        )
    if extra:
        print(f"  {kw_sec}: rows added from the log: {', '.join(extra)}")
    dropped = sorted(listed - in_log)
    if dropped:
        print(f"  rows dropped (no tier reports them): {', '.join(dropped)}")
    pre_rows, post_rows = [], []
    for sec, items in PRE_ROWS:
        pre_rows.append(("section", None, sec, False))
        items = [(k, lab) for k, lab in items if k in in_log]
        if sec == kw_sec:
            items += [(k, k) for k in extra]
        for key, lab in items:
            pre_rows.append(("row", key, lab, sec == kw_sec))  # italic: searched words
        if sec == kw_sec:
            pre_rows.append(("section", None, "Perturbing cosolvent", False))
            for lab, _keys in COSOLVENT_GROUPS:
                pre_rows.append(("row", "grp:" + lab, lab, False))
    post_rows.append(("section", None, "Atom type over the offset limit", False))
    for a in REJ_ATOMS:
        post_rows.append(("row", "rej:" + a, ATOM_LABEL[a], False))
    post_rows.append(("section", None, "Completeness after rejection", False))
    for key, lab in POST_ROWS:
        post_rows.append(("row", "post:" + key, lab, False))
    return pre_rows, post_rows


def row_values(B: dict, groups: dict) -> dict:
    """``{tier: {row key: (filtered, unique)}}`` of the parsed reports ``B`` and the
    pooled cosolvent counts ``groups``."""
    vals = {}
    for t in TIERS:
        v = {}
        for key, (f, u, _thr, _sec) in B[t]["pre"].items():
            v[key] = (f, u)
        for lab, fu in groups[t].items():
            if fu is not None:
                v["grp:" + lab] = fu
        for a, (f, u) in B[t]["rej"].items():
            v["rej:" + a] = (f, u)
        for key, (f, u, _thr, _sec) in B[t]["post"].items():
            v["post:" + key] = (f, u)
        vals[t] = v
    return vals


def drop_empty_rows(pre_rows: list, post_rows: list, vals: dict) -> tuple[list, list]:
    """The rows without those that remove no record at any tier (named on stdout)."""

    # rows that remove no record at any tier carry no data; leave them out (the source
    # data keep them, and Supplementary Table 3 lists every criterion and search term)
    def _empty(row):
        return row[0] == "row" and all(
            (vals[t].get(row[1]) or (0, 0))[0] == 0 for t in TIERS
        )

    empty = [r[2] for r in pre_rows + post_rows if _empty(r)]
    if empty:
        print(
            f"  rows without a removed record at any tier (not drawn): {', '.join(empty)}"
        )
    pre_rows = [r for r in pre_rows if not _empty(r)]
    post_rows = [r for r in post_rows if not _empty(r)]
    return pre_rows, post_rows


def _draw_candidate_fates(fig, B: dict, n_cand: int, label_w, top_a, h_a, W, H) -> None:
    """Panel a: per tier, the candidate records scored, removed after and before scoring."""
    ax = fig.add_axes(
        [(label_w + 2) / W, (H - top_a - h_a) / H, (W - label_w - 40) / W, h_a / H]
    )
    ys = np.arange(len(TIERS))[::-1]
    grey_pre, grey_post = "#D2D2D2", "#8F8F8F"
    for y, t in zip(ys, TIERS):
        b = B[t]
        pre, post, fin = b["pre_total"][0], b["post_total"][0], b["final"][0]
        assert pre + post + fin == n_cand
        ax.barh(y, fin, height=0.66, color=sp.TIER_COLORS[t], lw=0)
        ax.barh(y, post, left=fin, height=0.66, color=grey_post, lw=0)
        ax.barh(y, pre, left=fin + post, height=0.66, color=grey_pre, lw=0)
        ax.text(
            fin / 2,
            y,
            f"{fmt(fin)} scored",
            ha="center",
            va="center",
            fontsize=sp.FS_SMALL,
            color=LABEL_INK if t == "unfiltered" else "white",
        )
        ax.text(
            n_cand * 1.01,
            y,
            f"{fmt(pre)} before, {fmt(post)} after scoring",
            ha="left",
            va="center",
            fontsize=sp.FS_SMALL,
            color="#444444",
        )
        ax.text(
            -0.01,
            y,
            t,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=sp.FS_TICK,
            color="black",
        )
    ax.set_xlim(0, n_cand)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Candidate chains (n = {n_cand:,})")  # "chain" only (review 2.1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.legend(
        handles=[
            Patch(color=sp.TIER_COLORS["moderate"], label="Scored"),
            Patch(color=grey_post, label="Removed after scoring"),
            Patch(color=grey_pre, label="Removed before scoring"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=3,
        handlelength=1.0,
        fontsize=sp.FS_TICK,
        borderaxespad=0.2,
        columnspacing=1.2,
    )
    sp.fig_label(fig, "a", 1, 3)


def write_source_data(B: dict, groups: dict) -> None:
    """``S3_filter_losses.csv`` (every parsed row, long format) and
    ``S3_cosolvent_groups.csv`` (the pooled rows of panel b)."""
    dd = sp.out_dir("suppfigs_a_data")
    dd.mkdir(parents=True, exist_ok=True)
    with open(dd / "S3_filter_losses.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tier", "stage", "criterion", "threshold", "filtered", "unique"])
        for t in TIERS:
            b = B[t]
            for key, (f, u, thr, _sec) in b["pre"].items():
                w.writerow([t, "pre-scoring", key, thr or "", f, u])
            for a, (f, u) in b["rej"].items():
                w.writerow([t, "offset rejection (shift type)", a, "", f, u])
            for key, (f, u, thr, _sec) in b["post"].items():
                w.writerow([t, "post-scoring", key, thr or "", f, u])
            for key in ("pre_total", "post_total", "remaining", "final"):
                w.writerow([t, "total", key, "", b[key][0], ""])
    with open(dd / "S3_cosolvent_groups.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["tier", "cosolvent", "search_terms", "filtered", "unique"])
        for t in TIERS:
            for lab, keys in COSOLVENT_GROUPS:
                fu = groups[t][lab]
                w.writerow([t, lab, "; ".join(keys), *(fu or ("", ""))])


def main():
    """Parse the build log, draw S3 and write its source data; returns the reports."""
    sp.parse_args(sp.cli(__doc__))
    text = LOG.read_text(errors="ignore")
    B = dict(zip(TIERS, parse_blocks(text)))
    n_cand = B["unfiltered"]["pre_total"][1]
    for t in TIERS:
        assert B[t]["pre_total"][1] == n_cand and B[t]["final"][1] == n_cand

    # ---- report (checked against numbers.tex / writing plan Appendix A3) --------------
    print("candidate records:", n_cand)
    for t in TIERS:
        b = B[t]
        print(
            f"{t:10s} pre {b['pre_total'][0]:6d} ({b['pre_total'][2]} %)  remaining {b['remaining'][0]}"
            f"  post {b['post_total'][0]}  final {b['final'][0]}"
        )

    # ---- figure ---------------------------------------------------------------------
    # Rows follow the log: a criterion no tier reports is dropped, and a keyword criterion
    # that PRE_ROWS does not list is appended to its section in log order. The cosolvent
    # terms are pooled into COSOLVENT_GROUPS (one row per cosolvent).
    groups = cosolvent_group_counts(B)
    pre_rows, post_rows = panel_rows(B)

    vals = row_values(B, groups)
    # the unfiltered report omits criteria it never applies; keep them "not applied"
    for k in [r[1] for r in pre_rows if r[0] == "row"]:
        missing = [t for t in TIERS if k not in vals[t]]
        if missing:
            print(f"  criterion '{k}' not applied at: {', '.join(missing)}")

    pre_rows, post_rows = drop_empty_rows(pre_rows, post_rows, vals)

    row_h = 2.2  # 2.2 mm per row keeps figure and legend on one page
    label_w = 40.0
    col_w = (sp.W_DOUBLE - 4 - label_w) / 4
    h_a = 17.0
    h_b = row_positions(pre_rows)[1] * row_h
    h_c = row_positions(post_rows)[1] * row_h
    # vertical budget (mm): a's key and bars, then for b and c a letter line that also
    # holds the bar key (b only), the tier headers, the rows, tick labels and a centred
    # axis title
    top_a, gap_b, gap_c, bottom = 8.0, 17.0, 14.0, 9.0
    H = top_a + h_a + gap_b + h_b + gap_c + h_c + bottom
    fig = sp.figure(sp.W_DOUBLE, H)
    W = sp.W_DOUBLE

    # ---- a: fate of the candidate records ------------------------------------------------
    _draw_candidate_fates(fig, B, n_cand, label_w, top_a, h_a, W, H)

    # ---- b: pre-scoring criteria -------------------------------------------------------
    def axis_title(y_mm, text):
        """Axis title centred under the four tier columns."""
        x_mid = 2 + label_w + (4 * col_w - 4) / 2
        fig.text(
            x_mid / W, 1 - y_mm / H, text, fontsize=sp.FS_BODY, ha="center", va="top"
        )

    xmax_b = 8000  # the strict missing-values bar (7,548 in v0.4.3) ran past 7,500
    y_b = top_a + h_a + gap_b
    draw_grid(fig, pre_rows, vals, 2, y_b, row_h, col_w, label_w, xmax_b)
    sp.fig_label(fig, "b", 1, y_b - 9.5)
    axis_title(y_b + h_b + 5.0, "Chains removed before scoring")
    # bar key on the panel-letter line, right-aligned, clear of the tier headers
    fig.legend(
        handles=[
            Patch(color=FILT_GREY, label="Failing the criterion (first number)"),
            Patch(
                color=sp.TIER_COLORS["moderate"],
                label="Failing only this criterion (in parentheses)",
            ),
        ],
        loc="upper right",
        bbox_to_anchor=(1 - 2 / W, 1 - (y_b - 10.0) / H),
        ncol=2,
        handlelength=1.0,
        fontsize=sp.FS_TICK,
        borderaxespad=0.0,
        columnspacing=1.2,
    )

    # ---- c: post-scoring -------------------------------------------------------------
    y_c = y_b + h_b + gap_c
    xmax_c = 2000  # room right of the 1,220 bar for its label
    draw_grid(fig, post_rows, vals, 2, y_c, row_h, col_w, label_w, xmax_c)
    sp.fig_label(fig, "c", 1, y_c - 6.5)
    axis_title(y_c + h_c + 5.0, "Chains affected after scoring (bars as in b)")

    out = sp.save(fig, "S3")
    print("wrote", out, f"({W:.0f} x {H:.0f} mm)")

    write_source_data(B, groups)
    return B


if __name__ == "__main__":
    main()
