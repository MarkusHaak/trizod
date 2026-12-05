"""Compare TriZOD's LACS port with BMRB's own LACS reports.

BMRB ran its MATLAB LACS on the NMR-STAR 2.1 files and published one report
per entry, for CA, CB, C' and HA (no 15N or HN). Each report lists the points
(X, Y per residue, outliers marked), the two fitted lines and the offset.
Two comparisons, per atom type:

* fit: the report's own points go through the port's two-line fit. The input
  is the same, so a difference comes from the fit alone, or from the print:
  the points are printed to 0.01 ppm, and a point printed at exactly +-t
  (the split of the two lines) may have lain on either side in MATLAB,
  whose X carried floating-point noise or more digits than the print.
  "fit, no tie" leaves out the reports with such a point.
* end-to-end: the port runs on the chain parsed from the BMRB snapshot. Input
  differences (entries remediated since, a different chain) add to the fit
  differences. Only entries with one chain (one shift list, one entity) are
  used. "Same input" counts the entries whose report points all match ours.

BMRB prints -intercept; TriZOD keeps +intercept, so BMRB's values are negated.
Fetch the reports first with scripts/download_lacs_reports.py.

Usage:
    uv run python scripts/compare_lacs_bmrb.py [--max-entries N] [--workers N]
        [--bmrb-dir DIR] [--lacs-dir DIR] [--lacs-module PATH] [--out NPZ]

``--lacs-module`` runs another lacs.py (for example an older version saved
with ``git show <rev>:trizod/lacs/lacs.py``) end-to-end beside the current one.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import numpy as np

from trizod import paths

#: Report saveframe atom -> TriZOD atom, and ord.m's two-line split (ppm).
ATOMS = {"CA": ("CA", 1.0), "CB": ("CB", 1.0), "HA": ("HA", 6.0), "CO": ("C", 6.0)}
_RC_COL = {"CA": 0, "CB": 1, "HA": 2, "C": 3}
_ATOM_ORDER = [atom for atom, _ in ATOMS.values()]
#: A point matches a printed one within half the printed 0.01 ppm (plus slack
#: for the binary representation of the printed value).
_PRINT_TOLERANCE = 0.0051


class Comparison(NamedTuple):
    """One report's offsets for one atom, in ppm with TriZOD's sign; None
    where there is no value."""

    entry: str
    bmrb: float  # BMRB's report
    fit: float | None  # the port's fit of the report's own points
    e2e: float | None  # the port on the chain parsed from the snapshot
    other: float | None  # --lacs-module on that chain
    same_input: bool  # that chain's points are the report's
    tie: bool  # a report point lies at exactly +-t


def parse_bmrb_lacs_file(text: str) -> dict[str, dict]:
    """Per TriZOD atom: ``offset`` (BMRB sign), ``points`` (residue number,
    x, y, designator 0 outlier / 1 normal) and ``ends`` (line end points)."""
    out = {}
    for sf_atom, (atom, _) in ATOMS.items():
        match = re.search(
            rf"save_LACS_CACB_{sf_atom}_output(.*?)\n\s*save_\s*\n", text, re.DOTALL
        )
        if not match:
            continue
        block = match.group(1)
        offset = re.search(r"_LACS_plot\.Y_axis_chem_shift_offset\s+(\S+)", block)
        if offset is None or offset.group(1) in (".", "?"):
            continue
        ends = {}
        for tag, val in re.findall(
            r"_LACS_plot\.(Line_\d_terminator_val_[xy]_\d)\s+(\S+)", block
        ):
            if val not in (".", "?"):
                ends[tag] = float(val)
        points = [
            (int(m[0]), float(m[2]), float(m[3]), int(m[4]))
            for m in re.findall(
                r"^\s*(\d+)\s+([A-Z]{3})\s+(-?[\d.]+)\s+(-?[\d.]+)\s+([01])\s*$",
                block,
                re.MULTILINE,
            )
        ]
        out[atom] = {"offset": float(offset.group(1)), "points": points, "ends": ends}
    return out


def chain_inputs(entry_id: str, bmrb_dir: Path):
    """(seq, observed shifts) of the entry's only chain, or None when the entry
    has no chain or more than one (one shift list, one entity)."""
    from trizod.bmrb import bmrb
    from trizod.constants import BACKBONE_ATOMS

    entry_dir = bmrb_dir / f"bmr{entry_id}"
    if not entry_dir.is_dir():
        return None
    try:
        entry = bmrb.BmrbEntry(entry_id, entry_dir)
        peptide_shifts = entry.get_peptide_shifts()
    except Exception:  # an entry the parser rejects has no chain to compare
        return None
    if len(peptide_shifts) != 1:
        return None
    ((key, value),) = peptide_shifts.items()
    seq = getattr(entry.entities.get(key[2]), "seq", None)
    if not seq:
        return None
    ret = bmrb.get_valid_bbshifts(value[0], seq)
    if ret is None:
        return None
    arr, mask = ret
    obs = {}
    for atom in ("C", "CA", "CB", "HA", "H", "N"):
        col = BACKBONE_ATOMS.index(atom)
        obs[atom] = np.where(mask[:, col], arr[:, col], np.nan)
    return seq, obs


def _load_module(path: str | None):
    """The lacs.py at ``path`` as a module (``--lacs-module``), or None."""
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("lacs_other", path)
    module = importlib.util.module_from_spec(spec)
    # dataclasses under `from __future__ import annotations` look their module up
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _same_points(ours, printed) -> bool:
    """True if every printed point is one of ours to the printed 0.01 ppm, one
    to one (matched by value: residue numbers of the 2.1 files can differ)."""
    if len(ours) != len(printed):
        return False
    free = np.ones(len(ours), dtype=bool)
    for x, y in printed:
        hit = np.where(
            free
            & (np.abs(ours[:, 0] - x) < _PRINT_TOLERANCE)
            & (np.abs(ours[:, 1] - y) < _PRINT_TOLERANCE)
        )[0]
        if not len(hit):
            return False
        free[hit[0]] = False
    return True


def compare_entry(job):
    """All comparisons of one entry:
    {atom: (bmrb, fit, e2e, other, same_input, tie)}."""
    entry_id, lacs_dir, bmrb_dir, other_path = job
    from trizod.lacs import lacs

    text = (Path(lacs_dir) / f"bmr{entry_id}_LACS.str").read_text()
    reports = parse_bmrb_lacs_file(text)
    if not reports:
        return entry_id, {}
    inputs = chain_inputs(entry_id, Path(bmrb_dir))
    other = _load_module(other_path)
    result = {}
    for atom, rep in reports.items():
        threshold = dict(ATOMS.values())[atom]
        bmrb_value = -rep["offset"]

        pts = np.array([(x, y) for _, x, y, _ in rep["points"]]).reshape(-1, 2)
        fit = None
        # A point printed at exactly +-t may lie on either side of the split
        # in MATLAB (floating-point noise, or more digits than the print).
        tie = bool(np.any(np.isclose(np.abs(pts[:, 0]), threshold, atol=1e-9)))
        if len(pts):
            lines = lacs._two_line_fit(pts[:, 0], pts[:, 1], threshold)
            intercepts = [line[0] for line in lines if line is not None]
            fit = lacs._round_offset(np.mean(intercepts)) if intercepts else None

        e2e = other_value = None
        same_input = False
        if inputs is not None:
            seq, obs = inputs
            nums = np.arange(1, len(seq) + 1)
            ours = lacs._fit_13c(
                seq, nums, obs["CA"], obs["CB"], obs[atom], _RC_COL[atom], threshold
            )
            if ours is not None:
                e2e = ours.offset
                same_input = _same_points(np.column_stack([ours.x, ours.y]), pts)
            if other is not None:
                other_value = other.compute_lacs_offsets(seq, nums, obs)[atom]
        result[atom] = (bmrb_value, fit, e2e, other_value, same_input, tie)
    return entry_id, result


def summarise(label: str, bmrb_vals, our_vals) -> None:
    """Print how far ``our_vals`` lie from ``bmrb_vals`` (pairs without a value
    of ours are counted, not compared)."""
    pairs = [(b, o) for b, o in zip(bmrb_vals, our_vals) if o is not None]
    missing = len(bmrb_vals) - len(pairs)
    if not pairs:
        print(f"  {label:<14} no data")
        return
    b, o = np.array(pairs).T
    diff = np.abs(o - b)
    r = np.corrcoef(b, o)[0, 1] if np.std(b) > 0 and np.std(o) > 0 else np.nan
    print(
        f"  {label:<14} n={len(pairs):>5} (no value {missing:>4})  "
        f"median|d|={np.median(diff):.3f}  mean|d|={np.mean(diff):.4f}  "
        f"<=0.01 {np.mean(diff <= 0.0101):6.1%}  <=0.1 {np.mean(diff <= 0.1001):6.1%}"
        f"  <=0.3 {np.mean(diff <= 0.3001):6.1%}  max={diff.max():.2f}  r={r:.4f}"
    )


def main():
    """Compare every report with the port, print the summary, save the values."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--max-entries", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bmrb-dir", default=str(paths.RAW_BMRB))
    parser.add_argument("--lacs-dir", default=str(paths.EXT_BMRB_LACS))
    parser.add_argument("--lacs-module", default=None)
    parser.add_argument("--out", default=str(paths.LACS_COMPARISON))
    args = parser.parse_args()

    lacs_dir = Path(args.lacs_dir)
    ids = sorted(
        (
            m.group(1)
            for p in lacs_dir.glob("bmr*_LACS.str")
            if (m := re.match(r"bmr(\d+)_LACS\.str", p.name))
        ),
        key=int,
    )
    if not ids:
        raise SystemExit(f"no LACS reports in {lacs_dir}: run download_lacs_reports.py")
    ids = ids[: args.max_entries]
    jobs = [(i, str(lacs_dir), args.bmrb_dir, args.lacs_module) for i in ids]
    with get_context("spawn").Pool(args.workers) as pool:
        results = dict(pool.imap_unordered(compare_entry, jobs, chunksize=16))

    rows = {atom: [] for atom in _ATOM_ORDER}
    for entry_id in ids:
        for atom, values in results.get(entry_id, {}).items():
            rows[atom].append(Comparison(entry_id, *values))

    print(f"LACS reports: {len(ids)}")
    for atom in _ATOM_ORDER:
        data = rows[atom]
        print(f"\n{atom}: {len(data)} reports with an offset")
        if not data:
            continue
        bmrb_vals = [d.bmrb for d in data]
        summarise("fit", bmrb_vals, [d.fit for d in data])
        no_tie = [d for d in data if not d.tie]
        summarise("fit, no tie", [d.bmrb for d in no_tie], [d.fit for d in no_tie])
        summarise("end-to-end", bmrb_vals, [d.e2e for d in data])
        same = [d for d in data if d.same_input]
        summarise("same input", [d.bmrb for d in same], [d.e2e for d in same])
        if args.lacs_module:
            summarise("other e2e", bmrb_vals, [d.other for d in data])
            summarise("other same in", [d.bmrb for d in same], [d.other for d in same])

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    save = {}
    for atom in _ATOM_ORDER:
        data = rows[atom]
        save[f"{atom}_entry"] = np.array([d.entry for d in data])
        for name in ("bmrb", "fit", "e2e", "other"):
            values = [getattr(d, name) for d in data]
            save[f"{atom}_{name}"] = np.array(
                [np.nan if v is None else v for v in values], dtype=float
            )
        save[f"{atom}_same_input"] = np.array([d.same_input for d in data], dtype=bool)
        save[f"{atom}_tie"] = np.array([d.tie for d in data], dtype=bool)
    np.savez(out, **save)
    print(f"\nPer-entry values: {out}")


if __name__ == "__main__":
    main()
