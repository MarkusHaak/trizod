"""Shared style and data paths for the TriZOD paper figures (main + Supplementary).

Every generator in ``scripts/figures/paper/`` imports this module first, so all
figures share one look and one set of inputs:

* **Size.** Artwork is drawn at its final size and placed at 1:1: 160 mm for the
  full text width (``W_DOUBLE``), 78 mm for a half-width cell (``W_SINGLE``);
  both fit Nature's 180 mm / 88 mm limits. Use :func:`figure` with millimetres.
* **Type.** Sans-serif (Arial, falling back to Helvetica / DejaVu Sans). All text
  is 7 pt (``FS_BODY`` = ``FS_TICK`` = 7: axis titles, tick labels, legends,
  direct labels), panel letters are 8 pt bold lower case (``FS_PANEL``), and
  nothing is smaller than ``FS_SMALL`` = 6 pt (NCS sets no text below 5 pt at
  final size). :func:`save` enforces the floor on every text item, including
  generator-local sizes and sub/superscripts, and labels log axes with plain
  numbers (1, 10, 100, 1,000) instead of 10^n, whose exponent matplotlib sets at
  70 % of the tick size. Lay text out at ``FS_SMALL`` or larger, so the floor
  never moves it after layout. Fonts are embedded as TrueType
  (``pdf.fonttype = 42``) so the PDFs stay editable.
* **Colour.** One colour per entity, in every main and Supplementary figure
  (story blueprint 6.8; ``reports/story/STYLE_NOTES.md``), each with a second cue
  in :data:`ENTITY`: TriZOD release black filled, CheZOD1325 grey ``#8C8C8C``
  open, CheZOD117 vermillion triangle, TriZOD test set blue circle, training
  bluish green; removed / excluded items light grey with hatching (patches) or
  a dash (lines), never a hue. Replicate conditions use :data:`COND` (same black,
  different bluish green, different but state-clean bluish green open). The four
  nested tiers use one sequential reddish-purple ramp, light = permissive
  (unfiltered) to dark = strict, so "darker is stricter"; shift count k is a
  brown-to-gold ramp (``trizod_k``: none of the entity hues, no grey). Two groups
  of one entity (ordered and disordered residues) differ by marker and fill in ink
  (:data:`CONTRAST`), never by grey, which is CheZOD1325.
* **Output.** Vector PDF into the directory given by the required ``--out-dir``
  argument (the draft's ``Figures/paper``; :func:`set_out_dir`), data tables into
  its sub-folders; an optional PNG preview goes to a scratch directory for visual
  checks only.

Data are read from the build that :func:`paper_config.resolve` selects: by default the build
of record (``paper_config.BUILD_OF_RECORD``, the bundle behind the dataset version
``paper_config.RECORD_VERSION``); the ``TRIZOD_*`` variables select another build and
``$TRIZOD_CACHE_DIR`` moves the caches (``README.md``, "Selecting the build"). A default
build that is not the current dataset version stops :func:`parse_args`.
``scripts/manuscript/make_numbers.py`` resolves its paths with the same code.

Float32 columns of the release (G-scores, pH, temperature, offsets) are read with
:func:`widen` / :func:`arr`, which give back the stored decimal value, so a G stored as
0.35 passes ``G >= G_DIS``; condition differences go through :func:`abs_diff`.

Run generators from the code checkout with
``uv run --extra figures --with pyarrow python scripts/figures/paper/<script>.py --out-dir <draft>/Figures/paper``
(``README.md`` lists every generator). Never import pyarrow in a process that
runs the scoring pipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import text as mtext
from matplotlib import ticker as mticker

# ----------------------------------------------------------------------------------
# paths: the build is chosen in paper_config (shared with scripts/manuscript/make_numbers.py)
# ----------------------------------------------------------------------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_config as pc

from trizod.dataset import release_info
from trizod.io.fasta import read_fasta  # noqa: F401 (re-exported: sp.read_fasta)

REPO = pc.REPO  # the code checkout: scripts/, docs/, trizod/
# git-ignored caches of the generators (raw scan, mmseqs, PANAV loops, recovery runs); each
# is keyed by its inputs (paper_config.keyed_json / input_key: snapshot, build or release
# digest, code digest, command and MMseqs2 version), so one cache folder serves every build
TMP = pc.cache_root()
B = pc.resolve()  # the build of record unless TRIZOD_* variables select another
ROOT = B.root
_L = B.layout
DATA = _L.data
PQ_DIR = B.release
PQ_MAIN = B.pq_main
PQ_SHIFTS = B.pq_shifts
BUNDLE = B.bundle
REBUILD_LOG = B.log
PKL_DIR = B.pkl
_MANIFEST = pc.read_manifest(B)
RELEASE = _MANIFEST.get("version", "2026-11")  # release label, e.g. "2026-11"
PIPELINE = _MANIFEST.get("pipeline_version", pc.BUILD_OF_RECORD)
# The TriZOD test set's name in every figure: its short name, "TriZOD397", built from the
# bundle's count of test chains, as the draft's \TriZODTest is from \nTestTriZOD
# (make_numbers.py counts the same test/TriZOD_test_set.fasta). Without a readable
# MANIFEST (a test run with no build) it is the plain "TriZOD test set".
_N_TEST_TRIZOD = _MANIFEST.get("test_sets", {}).get("TriZOD_test")
TRIZOD_TEST = (
    release_info.testset_short_name(_N_TEST_TRIZOD)
    if _N_TEST_TRIZOD
    else release_info.TEST_SET_NAME
)
CHEZOD_VER = B.chezod_ver  # the CheZOD reproduction run ($TRIZOD_CHEZOD_VER)
CHEZOD = _L.ext_chezod
CHEZOD_1325 = _L.ext_chezod_1325
PANAV = _L.ext_panav
BMRB_LACS = _L.ext_bmrb_lacs
RAW_BMRB = _L.raw_bmrb

# Output directory (the draft's Figures/paper). Unset until a generator's main() parses
# its required --out-dir (parse_args), so importing a generator as a library -- as
# scripts/manuscript/make_numbers.py does -- never writes anywhere.
FIG_DIR: Path | None = None
# PNG previews only when TRIZOD_FIG_PREVIEW_DIR is set (Path("") is ".", which is truthy, so the
# old `Path(...) or None` wrote previews into the current directory; fixed 2026-10-31)
_preview = os.environ.get("TRIZOD_FIG_PREVIEW_DIR")
PREVIEW_DIR = Path(_preview) if _preview else None


def set_out_dir(path) -> Path:
    """Direct every later :func:`save` / :func:`out_dir` to ``path``."""
    global FIG_DIR
    FIG_DIR = Path(path)
    return FIG_DIR


def out_dir(sub: str | None = None) -> Path:
    """The output directory (``--out-dir``), or its sub-folder ``sub`` (not created)."""
    if FIG_DIR is None:
        raise RuntimeError(
            "no output directory: pass --out-dir <draft>/Figures/paper "
            "(or call style_paper.set_out_dir() first)"
        )
    return FIG_DIR if sub is None else FIG_DIR / sub


def cli(doc: str | None) -> argparse.ArgumentParser:
    """Argument parser of a generator, with the required ``--out-dir``."""
    ap = argparse.ArgumentParser(description=(doc or "").split("\n")[0])
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="figure directory of the manuscript draft (<draft>/Figures/paper); "
        "PDFs go here, data tables into its source_data/, fig3_data/ and "
        "suppfigs_*_data/ sub-folders",
    )
    return ap


def parse_args(ap: argparse.ArgumentParser, argv=None) -> argparse.Namespace:
    """Parse ``argv`` with ``ap`` (from :func:`cli`), check the build and set the output
    directory."""
    args = ap.parse_args(argv)
    pc.require_one_build(B)
    pc.require_current(B, release_version())
    set_out_dir(args.out_dir)
    return args


def release_version() -> str | None:
    """``dataset_version`` of the release Parquet's metadata (None when it records none)."""
    import pyarrow.parquet as pq

    md = pq.read_schema(PQ_MAIN).metadata or {}
    v = md.get(b"dataset_version")
    return v.decode() if v else None


# ----------------------------------------------------------------------------------
# constants shared by the analyses
# ----------------------------------------------------------------------------------
TIERS = ["unfiltered", "tolerant", "moderate", "strict"]  # permissive -> strict
RANK = {t: i for i, t in enumerate(TIERS)}
# The G-score cuts are set in paper_config (one place for figures and numbers); disordered at
# G >= cut. G_ORD: ordered below; G_DIS: the binary cut; G_CONF: confidently disordered.
G_ORD, G_DIS, G_CONF = pc.G_ORD, pc.G_DIS, pc.G_CONF
# split values of the release Parquet: the two test sets, never training
TEST_SPLITS = pc.TEST_SPLITS
BACKBONE_ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]
# the seven scoring atom types (the shift table's is_backbone rows) and all other atoms,
# grouped by nucleus: (row label, atom IDs or None for "all other atoms"). The rows of
# Fig. 2b and Supplementary Fig. S26; the barcode of Fig. 2a draws the scoring rows.
ATOM_ROWS = {
    "H": [("H", ("H",)), ("Hα", ("HA", "HA2", "HA3")),
          ("Hβ", ("HB", "HB1", "HB2", "HB3")), ("other", None)],
    "C": [("Cα", ("CA",)), ("Cβ", ("CB",)), ("C′", ("C",)), ("other", None)],
    "N": [("N", ("N",)), ("other", None)],
}  # fmt: skip

# "Perturbed" / "other sample" (Fig. 3a, Supplementary Fig. S8 and every analysis that sets
# such chains apart): the sample is not a native protein in aqueous solution. ONE rule,
# :func:`is_perturbed`; the fibril states that S8 listed until 16 Nov 2026 ("fibril",
# "fibrils", "amyloid fibril") are all solid-state samples in the 2026-11 release, so the
# solid-state criterion covers them.
NON_NATIVE_STATES = frozenset({"denatured", "unfolded", "molten globule", "misfolded"})
HIGH_PRESSURE_BAR = 400.0  # bar; the writing plan's "high pressure" cut (Appendix A12)


def membrane_sample(df):
    """Boolean Series: the chain's sample is a membrane mimetic.

    The release says so in ``membrane_mimetic_sample`` (the class rule of
    ``trizod/bmrb/membrane.py``: bilayer lipids and micelle formers at any concentration,
    additive detergents only at or above their CMC). ``membrane_mimetic`` names every class
    found, a sub-CMC additive included, so it is not the verdict. A null verdict counts as
    no membrane mimetic (none in v0.4.2 or v0.4.3)."""
    return df["membrane_mimetic_sample"].astype("boolean").fillna(False).astype(bool)


def is_perturbed(df, cosolvent=None, states: bool = True):
    """Boolean Series: the chain's sample is perturbed, i.e. it holds a cosolvent, was
    measured at >= :data:`HIGH_PRESSURE_BAR`, is deposited in one of
    :data:`NON_NATIVE_STATES`, is a solid-state sample or is a membrane-mimetic sample
    (:func:`membrane_sample`).

    ``df`` holds the release columns ``physical_state``, ``sample_state_evidence``,
    ``membrane_mimetic``, ``membrane_mimetic_sample`` and ``pressure_bar``, plus
    ``cosolvent_evidence`` unless ``cosolvent`` gives that evidence from elsewhere (Fig. 1a
    reads it from the chain's own samples in the raw NMR-STAR file). A missing value counts
    as not perturbed (ambient pressure, no cosolvent, solution state). ``states=False``
    drops the physical-state criterion, for analyses that match the state instead (the
    single-study pairs of ``fig3_replicates.one_factor_pairs``)."""
    import pandas as pd

    state = df["physical_state"].fillna("").astype(str).str.lower()
    cos = df["cosolvent_evidence"] if cosolvent is None else cosolvent
    cos = pd.Series(cos, index=df.index).fillna(False).astype(bool)
    press = pd.to_numeric(df["pressure_bar"], errors="coerce").fillna(0)
    out = (
        cos
        | (press >= HIGH_PRESSURE_BAR)
        | (df["sample_state_evidence"].fillna("").astype(str) == "solid")
        | membrane_sample(df)
    )
    return out | state.isin(NON_NATIVE_STATES) if states else out


def strict_denied_state(df) -> np.ndarray:
    """Per chain: its deposited physical state is one the strict tier denies (the pipeline's
    rule, ``trizod.bmrb.sample_state.denied_physical_states``; an ambiguous state counts
    only with ``cosolvent_evidence``)."""
    from trizod.bmrb.sample_state import (
        PHYSICAL_STATE_STRICT_DENY,
        denied_physical_states,
    )

    cor = df["cosolvent_evidence"].fillna(False).astype(bool).to_numpy()
    return np.asarray(
        denied_physical_states(
            df["physical_state"], PHYSICAL_STATE_STRICT_DENY, corroborated=cor
        ),
        bool,
    )


# ----------------------------------------------------------------------------------
# colours: one colour per entity, in every main and Supplementary figure
# ----------------------------------------------------------------------------------
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#8C8C8C",
}
INK = "#000000"  # text, axes and the TriZOD release
INK_SOFT = "#4D4D4D"  # secondary text, CI whiskers, separators
MARK_INK = "#333333"  # the marks of the supplementary panels drawn in ink only
GREY_CHEZOD = OKABE_ITO["grey"]  # CheZOD1325 (3.4:1 on white), always with open markers
GREY_REMOVED = "#B3B3B3"  # removed / excluded items, always hatched or dashed
HATCH = "////"  # hatching of removed / excluded areas (hatch colour = edgecolor)
DASH_REMOVED = (0, (3.0, 1.5))  # the line counterpart of the hatching


CAT = {
    # entities (story blueprint 6.8); their second cue (marker, fill, line) is in ENTITY
    "release": INK,  # TriZOD release, all chains: black, filled
    "chezod1325": GREY_CHEZOD,  # CheZOD1325 (and "run as CheZOD"): grey, open
    "chezod117": OKABE_ITO["vermillion"],  # CheZOD117 test set: vermillion triangle
    "test": OKABE_ITO["blue"],  # TriZOD test set: blue circle
    "train": OKABE_ITO["green"],  # training representatives: bluish green
    "removed": GREY_REMOVED,  # removed / excluded: light grey + HATCH / DASH_REMOVED
    "lacs": OKABE_ITO["skyblue"],  # LACS offset source (Supplementary Figs. 6, 15)
    # neutrals, not entities
    "neutral": INK_SOFT,  # secondary ink
    "light": "#BDBDBD",  # recessive guides: zero lines, links, card borders
    # cut-off lines (G = G_ORD / G_DIS / G_CONF, k = 8): 4.5:1 on white, so a thin
    # dotted cut still reads (dataviz review 2026-12; #BDBDBD was 1.9:1). Not #8C8C8C,
    # which is CheZOD1325.
    "cut": "#767676",
}

# One style for every cut-off line (the G and Z cuts, the shift-count cut, the
# far-outlier flag): thin, dotted, CAT["cut"]. Callers add zorder / ymax as needed.
# (dataviz review 2026-12: the cuts were dashed, dotted or solid depending on the figure)
CUT_KW = {"color": CAT["cut"], "lw": 0.6, "ls": (0, (1.2, 1.2))}

# The second cue of each entity, so a figure stays readable in grey scale and for
# colour-blind readers. Keys are those of CAT; use marker_kw(), line_kw(), patch_kw().
ENTITY = {
    "release": {"color": INK, "marker": "o", "mfc": INK, "ls": "-", "label": "TriZOD"},
    "chezod1325": {
        "color": GREY_CHEZOD,
        "marker": "o",
        "mfc": "white",
        "ls": "--",
        "label": "CheZOD1325",
    },
    "chezod117": {
        "color": CAT["chezod117"],
        "marker": "^",
        "mfc": CAT["chezod117"],
        "ls": "-",
        "label": "CheZOD117",
    },
    "test": {
        "color": CAT["test"],
        "marker": "o",
        "mfc": CAT["test"],
        "ls": "-",
        "label": TRIZOD_TEST,
    },
    "train": {
        "color": CAT["train"],
        "marker": "o",
        "mfc": CAT["train"],
        "ls": "-",
        "label": "Training",
    },
    "removed": {
        "color": GREY_REMOVED,
        "marker": "x",
        "mfc": "none",
        "ls": DASH_REMOVED,
        "hatch": HATCH,
        "label": "Removed",
    },
}

# Replicate pairs by their conditions (Fig. 4a, Supplementary Fig. S7g): same = black
# filled, different pH or temperature = black open. Since 2 Dec 2026 (dataviz review) no
# hue: bluish green is the training set; the state-clean subset is told apart by its block
# header, not by its markers.
COND = {
    "same": {"color": INK, "marker": "o", "mfc": INK, "label": "Same conditions"},
    "different": {
        "color": INK,
        "marker": "o",
        "mfc": "white",
        "label": "Different pH or temperature",
    },
    "different_state_clean": {
        "color": INK,
        "marker": "o",
        "mfc": "white",
        "label": "Different, without state differences",
    },
}

# Two groups of one entity (ordered vs disordered residues, chains that deviate from
# their replicates vs chains that agree): both in ink, told apart by marker and fill.
CONTRAST = {
    "focus": {"color": "#1A1A1A", "marker": "o", "mfc": "#1A1A1A"},
    "control": {"color": "#1A1A1A", "marker": "s", "mfc": "white"},
}


def _style(key_or_style) -> dict:
    """An ENTITY / COND / CONTRAST entry, given by its ENTITY key or as the dict itself."""
    return ENTITY[key_or_style] if isinstance(key_or_style, str) else key_or_style


def marker_kw(key_or_style, ms: float | None = None, mew: float = 0.8) -> dict:
    """``ax.plot`` keyword arguments for an entity's marker (no line).

    ``ax.plot(x, y, **sp.marker_kw("chezod117"))`` draws vermillion triangles;
    ``sp.marker_kw(sp.COND["different"])`` an open black circle.
    """
    st = _style(key_or_style)
    kw = {
        "ls": "",
        "marker": st["marker"],
        "color": st["color"],
        "mfc": st["mfc"],
        "mec": st["color"],
        "mew": mew,
    }
    if ms is not None:
        kw["ms"] = ms
    return kw


def line_kw(key_or_style, lw: float | None = None) -> dict:
    """``ax.plot`` / ``ax.step`` keyword arguments for an entity's line."""
    st = _style(key_or_style)
    kw = {"color": st["color"], "ls": st.get("ls", "-")}
    if lw is not None:
        kw["lw"] = lw
    return kw


def patch_kw(key_or_style) -> dict:
    """Keyword arguments for a bar or area of an entity (removed: white, hatched)."""
    st = _style(key_or_style)
    if st.get("hatch"):
        return {
            "facecolor": "white",
            "edgecolor": st["color"],  # hatch colour; lw=0 hides the outline
            "hatch": st["hatch"],
            "lw": 0,
        }
    return {"facecolor": st["color"], "edgecolor": "none", "lw": 0}


TIER_COLORS = {
    "unfiltered": "#D7A9CB",
    "tolerant": "#B86AA6",
    "moderate": "#86307A",
    "strict": "#3E0A45",
}
TIER_MARKERS = {"unfiltered": "o", "tolerant": "s", "moderate": "D", "strict": "^"}
TIER_EDGE = (
    "#262626"  # tier-marker edge (Fig. 1c, S7): keeps the pale unfiltered tier visible
)

# Per-residue shift count k (1-21) is drawn with one sequential map everywhere (the colour
# bar of Supplementary Fig. S2, the strips of Fig. 4b). Figures that bin chains by their
# median k (Fig. 3c) sample the map at each class centre, so a class colour matches the
# colour bar at its k. Since 12 Nov 2026 (figure review item 14) the map is a brown-to-gold
# ramp, "trizod_k": viridis put k <= 6 in the dark purple of the strict tier and k 7-15 in
# the bluish green of "different conditions" and training; cividis (the review's first
# option) has a neutral grey middle, which is CheZOD1325 (Fig. 3a, next to Fig. 3c), the
# "other sample" chains of Supplementary Fig. S8 and the density of Supplementary Fig. S2.
# Brown - ochre - gold avoids purple, green, blue, grey and the vermillion of CheZOD117,
# and its lightness rises monotonically (readable in grey scale and for colour-blind eyes).
# Darkened 2 Dec 2026 (dataviz review): the old gold end (#f3d75e) was 1.4:1 on white and the
# 16-21 class 1.7:1, below the 2:1 floor for marks; the class colours are now #623c0f,
# #a2721a and #c89c26 (lightest 2.55:1), still monotonic in lightness.
K_CMAP_COLORS = ["#4a2a0a", "#8a5a16", "#b98a1e", "#d0a62a"]  # k = 1 ... 21
K_CMAP = "trizod_k"


def _register_k_cmap() -> None:
    """Register :data:`K_CMAP` (once per process) so ``cmap="trizod_k"`` works anywhere."""
    from matplotlib.colors import LinearSegmentedColormap

    if K_CMAP not in mpl.colormaps:
        mpl.colormaps.register(LinearSegmentedColormap.from_list(K_CMAP, K_CMAP_COLORS))


_register_k_cmap()
K_RANGE = (1, 21)
K_CLASSES = {"≤6": (0, 6), "7–15": (7, 15), "16–21": (16, 21)}  # (lo, hi], inclusive hi


def k_color(k: float) -> str:
    """Hex colour of shift count ``k`` on the shared k scale (:data:`K_CMAP`)."""
    lo, hi = K_RANGE
    return mpl.colors.to_hex(mpl.colormaps[K_CMAP]((k - lo) / (hi - lo)))


K_CLASS_COLORS = {
    name: k_color((max(lo, K_RANGE[0]) + hi) / 2)
    for name, (lo, hi) in K_CLASSES.items()
}

# ----------------------------------------------------------------------------------
# sizes and rcParams
# ----------------------------------------------------------------------------------
MM = 1 / 25.4
# The draft (rostlab layout, A4, 2.5 cm margins) has a 160 mm text width, so artwork is
# drawn at that width and placed at 1:1 (half width: 78 mm, placed at 0.4875\textwidth).
# Both fit Nature's 180 mm / 88 mm limits.
W_SINGLE = 78.0
# Fig. 1 since 9 Dec 2026 (author review ME-97): panel a across the full width, then b, c
# and d in one row of this height and these widths (mm; 158 mm in all, inside the 160-mm
# text width)
FIG1_ROW_H = 54.0
FIG1_W = {
    "b": 60.0,
    "c": 44.0,
    "d": 54.0,
}  # b 57, d 57 until 10 Dec 2026 (b's density grew)
# plot areas of Fig. 1's second row, mm below each panel's top: the same top edge, close under
# the title (10 Dec 2026, author review ME-103: titles of b and c sat far above their plots)
FIG1_AX_TOP = 7.75
FIG1_AX_BOTTOM = 43.5
W_DOUBLE = 160.0

# Text sizes. Nature sets figure text at 5-7 pt at final size; the paper uses the top of
# that range for everything (blueprint 6.8). The draft's text width is 160 mm and the
# artwork is drawn at that width (half width: 78 mm), so it is placed at 1:1 and a size
# here is the size on the page.
TEXTWIDTH_MM = 160.0
PLACE_SCALE = TEXTWIDTH_MM / W_DOUBLE  # 1.0: placed at 1:1
MIN_PT_PLACED = 5.0  # NCS minimum at final size
FS_SMALL = 6.0  # the floor: nothing smaller (save() enforces it); cell values, notes
FS_TICK = 7.0  # tick labels and legends: the same 7 pt as all other text
FS_BODY = 7.0  # axis titles, direct labels, body text: Nature's 7 pt ceiling
FS_PANEL = 8.0  # bold lower-case panel letters (Nature: 8 pt)
SCRIPT_SHRINK = 0.7  # mathtext sub/superscript size relative to its base (fixed in mpl)
COMPACT_FROM = 1e5  # log axes reaching this value label 1,000 as 1k, 10^6 as 1M
assert FS_SMALL * PLACE_SCALE >= MIN_PT_PLACED

RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": FS_BODY,
    "axes.titlesize": FS_BODY,
    "axes.labelsize": FS_BODY,
    "xtick.labelsize": FS_TICK,
    "ytick.labelsize": FS_TICK,
    "legend.fontsize": FS_TICK,
    "legend.title_fontsize": FS_TICK,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.2,
    "ytick.minor.size": 1.2,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "axes.labelpad": 2.0,
    "axes.titlepad": 3.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,
    "patch.linewidth": 0.5,
    "hatch.linewidth": 0.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "savefig.dpi": 600,
    "figure.dpi": 150,
    "mathtext.default": "regular",
    # italic symbols (k, G, r) in the text face, in every figure (mathtext's own default is
    # DejaVu; dataviz review 2026-12: Fig. 1b and Supp. Fig. 8 set k in DejaVu Oblique)
    "mathtext.fontset": "custom",
    "mathtext.it": "Arial:italic",
    "mathtext.rm": "Arial",
}


def apply_style() -> None:
    """Set the paper's :data:`RC` in matplotlib (done once, when this module is imported)."""
    plt.rcParams.update(RC)


apply_style()


def figure(width_mm: float = W_DOUBLE, height_mm: float = 100.0, **kw):
    """A figure of the given size in millimetres (constrained layout off by default)."""
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM), **kw)
    # for axes_mm: the exact numbers, no round trip through inches
    fig._size_mm = (width_mm, height_mm)
    return fig


def axes_mm(fig, left: float, top: float, w: float, h: float, **kw):
    """Axes placed in millimetres, ``top`` measured from the top edge of ``fig`` (a figure
    of :func:`figure`)."""
    W, H = fig._size_mm
    return fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H], **kw)


def canvas_mm(fig, box):
    """An invisible axes over the panel ``box`` = (left, top, width, height) in mm, its data
    units mm from the panel's top-left corner (y down)."""
    x0, y0, w, h = box
    ax = axes_mm(fig, x0, y0, w, h)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axis_off()
    return ax


def panel_label(ax, letter: str, x: float = -0.18, y: float = 1.06, **kw) -> None:
    """Bold lower-case panel letter at the top-left of ``ax`` (axes fraction)."""
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        fontsize=FS_PANEL,
        fontweight="bold",
        va="bottom",
        ha="left",
        **kw,
    )


def fig_label(fig, letter: str, x_mm: float, y_mm_from_top: float) -> None:
    """Panel letter placed in figure millimetres (for panels without a single axes)."""
    w, h = fig.get_size_inches() / MM
    fig.text(
        x_mm / w,
        1 - y_mm_from_top / h,
        letter,
        fontsize=FS_PANEL,
        fontweight="bold",
        va="top",
        ha="left",
    )


TITLE_X = 3.4  # mm from the panel letter's left edge to its statement title


def panel_title(
    fig, text: str, x_mm: float = TITLE_X, y_mm_from_top: float = 0.0
) -> None:
    """A one-line statement title beside the panel letter of :func:`fig_label` (same top
    edge; 7 pt, ink). Fig. 1 since 9 Dec 2026 (author review ME-97): readers look at and
    remember a title that states the take-away (Borkin et al. 2015)."""
    w, h = fig.get_size_inches() / MM
    fig.text(x_mm / w, 1 - (y_mm_from_top + 0.45) / h, text, fontsize=FS_BODY,
             va="top", ha="left", color=INK)  # fmt: skip


def panel_head(
    fig, letter: str, title: str | None, x_mm: float = 0.0, y_mm_from_top: float = 0.0
) -> None:
    """The panel letter at (``x_mm``, ``y_mm_from_top``) and, unless ``title`` is empty,
    its statement title :data:`TITLE_X` to its right."""
    fig_label(fig, letter, x_mm, y_mm_from_top)
    if title:
        panel_title(fig, title, x_mm + TITLE_X, y_mm_from_top)


def direct_label(
    ax,
    x: float,
    y: float,
    text: str,
    dx_mm: float = 1.0,
    dy_mm: float = 0.0,
    ha: str = "left",
    va: str = "center",
    color: str = INK,
    fontsize: float = FS_BODY,
    **kw,
):
    """Write ``text`` beside the mark or line end at data point ``(x, y)``.

    The offset is in millimetres, so it does not change with the axis scale (log axes
    included). The text stays in ink; the coloured mark beside it carries the identity
    (blueprint 6.8). Use it instead of a legend wherever there is room.
    """
    from matplotlib.transforms import offset_copy

    tr = offset_copy(
        ax.transData, fig=ax.figure, x=dx_mm * MM, y=dy_mm * MM, units="inches"
    )
    kw.setdefault("clip_on", False)
    return ax.text(
        x, y, text, transform=tr, ha=ha, va=va, color=color, fontsize=fontsize, **kw
    )


# ----------------------------------------------------------------------------------
# minimum text size: plain log labels and a floor enforced at save time
# ----------------------------------------------------------------------------------
def count_label(n) -> str:
    """``n`` as an integer with thousands separators: 1,234."""
    return f"{int(n):,}"


def plain_number(x: float, compact: bool = False) -> str:
    """``x`` without an exponent: 0.01, 1, 10, 1,000 (``compact``: 1k, 10k, 1M)."""
    if x == 0:
        return "0"
    sign = "\N{MINUS SIGN}" if x < 0 else ""
    a = abs(x)
    if compact and a >= 1e3:
        for div, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
            if a >= div:
                return f"{sign}{a / div:g}{suffix}"
    if a >= 1:
        return sign + (f"{a:,.0f}" if float(a).is_integer() else f"{a:,g}")
    return sign + np.format_float_positional(a, precision=12, trim="-")


class PlainLogFormatter(mticker.LogFormatter):
    """Log-axis tick labels as plain numbers (see :func:`plain_number`).

    Matplotlib's default labels are 10^n, whose exponent is set at 70 % of the tick
    size (3.8 pt for 5.5 pt ticks). Plain numbers keep every glyph at the tick size.
    Axes that reach ``COMPACT_FROM`` switch to 1k / 10k / 1M to keep labels short.
    Which ticks get a label is decided by :class:`matplotlib.ticker.LogFormatter`.
    """

    def __call__(self, x, pos=None):
        s = super().__call__(abs(x), pos)  # the base class drops the sign (symlog)
        return self.fix_minus("-" + s) if x < 0 and s else s

    def _num_to_string(self, x, vmin, vmax):
        return plain_number(x, compact=max(abs(vmin), abs(vmax)) >= COMPACT_FROM)


_POW10 = re.compile(
    r"^(?P<pre>[^$]*?)"
    r"(?:10\$\^\{(?P<a>[-+\N{MINUS SIGN}]?\d+)\}\$"
    r"|\$(?:\\mathdefault\{)?10\^\{(?P<b>[-+\N{MINUS SIGN}]?\d+)\}\}?\$)"
    r"(?P<post>[^$]*)$"
)


def plain_power_of_ten(s: str) -> str:
    """Rewrite a label such as ``10$^{-2}$`` or ``≤$10^{3}$`` as 0.01 / ≤1,000."""
    m = _POW10.match(s)
    if not m:
        return s
    e = int((m["a"] or m["b"]).replace("\N{MINUS SIGN}", "-"))
    return m["pre"] + plain_number(10.0**e) + m["post"]


def _script_depth(s: str) -> int:
    """Deepest sub/superscript level in the mathtext parts of ``s`` (0 = none)."""
    parts = re.split(r"(?<!\\)\$", s)
    if len(parts) < 3 or len(parts) % 2 == 0:  # mathtext needs paired $
        return 0
    best = 0
    for math_part in parts[1::2]:
        depth, opened, pending = 0, [], False
        for ch in math_part:
            if ch in "^_":
                pending = True
            elif ch == "{":
                opened.append(pending)
                if pending:
                    depth += 1
                    best = max(best, depth)
                pending = False
            elif ch == "}":
                if opened and opened.pop():
                    depth -= 1
            elif pending and not ch.isspace():
                best = max(best, depth + 1)  # single-character script, e.g. x^2
                pending = False
    return best


def min_glyph_pt(t) -> float:
    """Size of the smallest glyph of text artist ``t`` (its scripts included)."""
    return t.get_fontsize() * SCRIPT_SHRINK ** _script_depth(t.get_text())


class NoExponentFormatter(mticker.Formatter):
    """Wrap a tick formatter so power-of-ten labels come out as plain numbers.

    Catches labels a generator sets explicitly, e.g. ``set_xticks(t, ["10$^{-2}$"])``,
    which matplotlib turns into a formatter that would re-create them at every draw.
    """

    def __init__(self, inner):
        self.inner = inner

    def set_axis(self, axis):
        super().set_axis(axis)
        self.inner.set_axis(axis)

    def set_locs(self, locs):
        self.inner.set_locs(locs)

    def __call__(self, x, pos=None):
        return plain_power_of_ten(self.inner(x, pos))

    def format_ticks(self, values):
        return [plain_power_of_ten(s) for s in self.inner.format_ticks(values)]

    def get_offset(self):
        return self.inner.get_offset()

    def format_data(self, value):
        return self.inner.format_data(value)

    def format_data_short(self, value):
        return self.inner.format_data_short(value)


_TRAILING_ZEROS = re.compile(r"^([\N{MINUS SIGN}-]?\d+)(?:\.0+|(\.\d*?[1-9])0+)$")


def trim_zeros(s: str) -> str:
    """A plain number without trailing zeros: 0.0 -> 0, 1.0 -> 1, 0.50 -> 0.5."""
    m = _TRAILING_ZEROS.match(s)
    return s if not m else m[1] + (m[2] or "")


class TrimZeroFormatter(NoExponentFormatter):
    """Wrap a linear axis's default formatter so ticks read 0, 0.2, ..., 1 (not 0.0 and
    1.0). Labels that are not plain numbers pass through unchanged."""

    def __call__(self, x, pos=None):
        return trim_zeros(self.inner(x, pos))

    def format_ticks(self, values):
        return [trim_zeros(s) for s in self.inner.format_ticks(values)]


def _trim_zero_labels(fig) -> int:
    """Wrap every default (ScalarFormatter) major formatter in :class:`TrimZeroFormatter`."""
    n = 0
    for ax in _all_axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if type(fmt) is mticker.ScalarFormatter:
                axis.set_major_formatter(TrimZeroFormatter(fmt))
                n += 1
    return n


def _all_axes(fig) -> list:
    """Every axes of ``fig``, inset axes and colour bars of insets included."""
    from matplotlib.axes import Axes

    return fig.findobj(lambda a: isinstance(a, Axes))


def _axes_ticks(fig):
    """``(axis, which)`` for both axes of every axes of ``fig``."""
    for ax in _all_axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            for which in ("major", "minor"):
                yield axis, which


def _plain_log_labels(fig) -> int:
    """Replace default 10^n log/symlog formatters (colour bars included); count them."""
    n = 0
    for axis, which in _axes_ticks(fig):
        if axis.get_scale() not in ("log", "symlog"):
            continue
        fmt = getattr(axis, f"get_{which}_formatter")()
        if isinstance(fmt, mticker.LogFormatterMathtext):  # SciNotation too
            getattr(axis, f"set_{which}_formatter")(
                PlainLogFormatter(
                    base=getattr(fmt, "_base", 10.0),
                    labelOnlyBase=fmt.labelOnlyBase,
                    minor_thresholds=fmt.minor_thresholds,
                    linthresh=getattr(fmt, "_linthresh", None),
                )
            )
            n += 1
    return n


def _floor_pass(fig, floor: float) -> int:
    """Raise every drawn text item whose smallest glyph is below ``floor``; count them."""
    n = 0
    for axis, which in _axes_ticks(fig):
        labs = [
            t
            for t in axis.get_ticklabels(which=which)
            if t.get_visible() and t.get_text()
        ]
        # Explicit power-of-ten labels: fix them in the formatter, which re-creates
        # the label text at every draw.
        fmt = getattr(axis, f"get_{which}_formatter")()
        if not isinstance(fmt, NoExponentFormatter) and any(
            plain_power_of_ten(t.get_text()) != t.get_text() for t in labs
        ):
            getattr(axis, f"set_{which}_formatter")(NoExponentFormatter(fmt))
            n += 1
        # Tick labels are re-created when the layout changes the tick count, so raise
        # the axis-level label size too; new ticks then start at the floor.
        sizes = {round(t.get_fontsize(), 3) for t in labs}
        if len(sizes) == 1 and min(sizes) < floor - 1e-6:  # uniform labels only
            axis.set_tick_params(which=which, labelsize=floor)
            n += 1
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not t.get_visible() or not s or not s.strip():
            continue
        s_new = plain_power_of_ten(s)
        if s_new != s:
            t.set_text(s_new)
            n += 1
        need = floor / SCRIPT_SHRINK ** _script_depth(s_new)
        if t.get_fontsize() < need - 1e-6:
            t.set_fontsize(need)
            n += 1
    return n


def enforce_min_text(fig, floor: float = FS_SMALL) -> int:
    """Make every glyph of ``fig`` at least ``floor`` pt; return the number of edits.

    Log axes get plain-number labels (:class:`PlainLogFormatter`), power-of-ten
    labels are written out (``10$^{-2}$`` -> 0.01), and any text item smaller than
    ``floor`` -- generator-local sizes, cell values, legend notes, colour-bar ticks --
    is raised to it. A label with sub/superscripts is raised until its scripts reach
    ``floor``. The figure is drawn between passes so tick labels and the layout engine
    see the final sizes.
    """
    n = _plain_log_labels(fig)
    for _ in range(4):
        fig.canvas.draw()  # create tick labels, run the layout engine
        k = _floor_pass(fig, floor)
        n += k
        if k == 0:
            break
    small = [
        (round(min_glyph_pt(t), 2), t.get_text()[:30])
        for t in fig.findobj(mtext.Text)
        if t.get_visible() and t.get_text().strip() and min_glyph_pt(t) < floor - 1e-6
    ]
    if small:
        print(f"style_paper: still below {floor} pt: {small[:5]}", file=sys.stderr)
    return n


def _drawn_texts(fig):
    """The text items ``fig`` draws: tick labels inside the view, labels, legends, notes."""
    for ax in _all_axes(fig):
        for axis in (ax.xaxis, ax.yaxis):
            try:
                ticks = axis._update_ticks()  # only the ticks inside the view
            except AttributeError:  # pragma: no cover - older/newer matplotlib
                ticks = axis.get_major_ticks()
            for tick in ticks:
                yield tick.label1
                yield tick.label2
            yield axis.label
            yield axis.offsetText
        yield from (ax.title, ax._left_title, ax._right_title)
        yield from ax.texts
        if ax.get_legend() is not None:
            yield from ax.get_legend().get_texts()
            yield ax.get_legend().get_title()
    yield from fig.texts
    for leg in fig.legends:
        yield from leg.get_texts()
        yield leg.get_title()


def text_outside(fig, tol_mm: float = 0.1) -> list:
    """Visible text items that reach beyond the canvas, so the PDF would clip them.

    Returns ``(text, mm beyond the edge)`` pairs. Raising all text to 7 pt can push a
    key or a tick label over the edge of a tightly laid-out panel; :func:`save` reports
    them.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    w, h = fig.bbox.width, fig.bbox.height
    px_per_mm = fig.dpi * MM
    out = []
    for t in _drawn_texts(fig):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(r)
        over = max(-bb.x0, -bb.y0, bb.x1 - w, bb.y1 - h) / px_per_mm
        if over > tol_mm:
            out.append((t.get_text()[:30].replace("\n", " "), round(float(over), 1)))
    return out


def save(fig, name: str, preview: bool = True, min_text: bool = True) -> Path:
    """Write ``<out-dir>/<name>.pdf`` (vector); PNG preview to PREVIEW_DIR if set.

    With ``min_text`` (default) the figure first passes :func:`enforce_min_text`,
    so no glyph is smaller than ``FS_SMALL`` and log axes carry plain numbers.
    Text that reaches beyond the canvas is reported on stderr (:func:`text_outside`).
    """
    fig_dir = out_dir()  # fail before the (slow) text-floor pass
    _trim_zero_labels(fig)  # 0 and 1, not 0.0 and 1.0 (default tick labels only)
    if min_text:
        n = enforce_min_text(fig)
        if n:
            print(
                f"style_paper: {name}: {n} text edit(s) to reach the {FS_SMALL} pt floor",
                file=sys.stderr,
            )
    outside = text_outside(fig)
    if outside:
        print(
            f"style_paper: {name}: text beyond the canvas (mm): {outside[:6]}",
            file=sys.stderr,
        )
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / f"{name}.pdf"
    fig.savefig(
        out, metadata={"Creator": "scripts/figures/paper", "CreationDate": None}
    )
    if preview and PREVIEW_DIR is not None:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PREVIEW_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------------
# small data helpers
# ----------------------------------------------------------------------------------
def widen(v) -> np.ndarray:
    """``v`` as a float64 array. A float32 value becomes the float64 of its shortest decimal
    form, the value that was stored: float32 0.35 reads 0.35, not 0.3499999940, so it passes
    ``G >= G_DIS`` like the same G read from ``scores.json``. Float64 input is unchanged."""
    a = np.asarray(v)
    if a.dtype == np.float32:
        return a.astype(str).astype(np.float64)
    return a.astype(np.float64)


def arr(v) -> np.ndarray:
    """List or array with None -> float64 array with NaN; float32 values as :func:`widen`."""
    if isinstance(v, np.ndarray) and v.dtype != object:
        return widen(v)
    vals = [np.nan if x is None else x for x in v]
    if any(isinstance(x, np.float32) for x in vals):
        return widen(np.array(vals, dtype=np.float32))
    return np.array(vals, dtype=float)


def abs_diff(a, b, decimals: int = 6) -> np.ndarray:
    """``|a - b|`` of two stored values (pH, temperature), rounded to ``decimals``: pH 6.8
    and 6.6 are 0.2 apart, so ``|dpH| <= 0.2`` holds at its edge whatever the float32 or
    float64 rounding of the two values. NaN stays NaN."""
    return np.round(np.abs(widen(a) - widen(b)), decimals)


_TABLES: dict = {}


def _main_table():
    """The release Parquet as an Arrow table, read once per process (Arrow tables are
    immutable, so every caller still gets its own pandas frame)."""
    if PQ_MAIN not in _TABLES:
        import pyarrow.parquet as pq

        _TABLES[PQ_MAIN] = pq.read_table(PQ_MAIN)
    return _TABLES[PQ_MAIN]


def load_main(columns=None):
    """The one-row-per-chain release Parquet as pandas (object strings, not arrow).

    pandas >= 3 maps strings to pyarrow-backed columns; element-wise Python access to those
    (map, iterrows, groupby lambdas) is ~100x slower, so strings become object columns. A
    column the release lacks raises ``KeyError``."""
    import pandas as pd

    t = _main_table()
    want = list(t.column_names) if columns is None else list(columns)
    unknown = [c for c in want if c not in set(t.column_names)]
    if unknown:
        raise KeyError(f"columns not in {PQ_MAIN}: {unknown}")
    df = t.select(want).to_pandas()
    for col in df.columns:
        if pd.api.types.is_string_dtype(df[col]) and df[col].dtype != object:
            df[col] = df[col].astype(object)
    return df


def load_tier_scores(tier: str, fields=("gscores", "zscores", "k")) -> dict:
    """Per-tier labels from the bundle: ``{ID: {field: array}}`` (JSONL)."""
    out = {}
    with open(BUNDLE / "scores" / tier / "scores.json") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            out[r["ID"]] = {
                f: arr(r[f]) if isinstance(r[f], list) else r[f] for f in fields
            }
    return out


_ID_RE = re.compile(r'^\{"ID":\s*"([^"]+)"')
_TIER_IDS: dict = {}


def load_tier_ids() -> dict:
    """``{tier: set(IDs scored at that tier)}`` from the bundle's per-tier scores.json.

    Reads only the leading ID of each line (``json`` for a line that does not start with
    it), not the per-residue arrays; read once per process, every caller gets copies."""
    if BUNDLE not in _TIER_IDS:
        ids = {}
        for t in TIERS:
            s = set()
            with open(BUNDLE / "scores" / t / "scores.json") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    m = _ID_RE.match(line)
                    s.add(m.group(1) if m else json.loads(line)["ID"])
            ids[t] = frozenset(s)
        _TIER_IDS[BUNDLE] = ids
    return {t: set(v) for t, v in _TIER_IDS[BUNDLE].items()}


def strictest_tier(tier_ids: dict) -> dict:
    """``{ID: strictest tier at which it is scored}``."""
    out = {}
    for t in TIERS:
        for i in tier_ids[t]:
            out[i] = t
    return out
