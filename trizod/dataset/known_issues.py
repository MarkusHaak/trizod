"""The known issues of a release, per chain.

``trizod dataset finalize`` (:mod:`trizod.dataset.finalize`) writes the
deposit's ``known_issues.tsv`` (``chain_id``, ``issue``, ``evidence``) from the
functions here. Every row states a property of a released chain, never a change
against another build. Every number comes from the release Parquet, the build's
BMRB pickle cache, or a table finalize is given; none is typed:

* :func:`temperature_placeholder_rows` -- chains whose deposited 273 K was read
  as not deposited (``temperature_placeholder``) and scored at the 298 K
  default;
* :func:`condition_issues` -- pH* / pD readings, temperatures read as Celsius
  or Fahrenheit although deposited as kelvin, pressures without a unit, read
  from the build's ``BmrbEntry`` pickles;
* :func:`construct_caveats`, :func:`ionic_drivers`, :func:`reviewed_issues` --
  per-chain tables finalize is given (construct and sample caveats, ionic
  strengths that contradict the sample's components) or reviewed by hand
  (``docs/dataset/known_issues_reviewed.tsv``), checked against the release;
* :func:`excluded_chains` -- the chains kept out of training by hand
  (``trizod/dataset/data/excluded_chains.tsv``), each checked to be in split
  ``excluded``;
* :func:`bound_overrides` -- the chains whose ``is_bound`` the reviewed
  override table sets (``trizod/dataset/data/bound_overrides.tsv``), each
  checked to carry it;
* :func:`chezod117_conditions`, :func:`few_scored_training` -- from the
  Parquet.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from trizod.align import STANDARD
from trizod.dataset import release_info as ri
from trizod.dataset.ids import natural_key

#: Columns of ``known_issues.tsv``.
KNOWN_ISSUES_COLUMNS = ("chain_id", "issue", "evidence")
#: The committed table of hand-reviewed known issues.
REVIEWED_TSV = Path("docs") / "dataset" / "known_issues_reviewed.tsv"
#: A pressure deposited in Pa below this value is a placeholder for one
#: atmosphere (86 chains deposit "1 Pa", one "1.013 Pa"); it is stored as
#: deposited, about 1e-5 bar.
PRESSURE_PLACEHOLDER_PA_MAX = 10.0
#: Where finalize ships the per-chain tables it was given: every
#: known_issues.tsv row that cites one names its path in the deposit.
INPUTS_DIR = "provenance/known_issues_inputs"
#: Evidence of a ``temperature_placeholder_rescore`` row.
TEMPERATURE_PLACEHOLDER_EVIDENCE = (
    "deposited 273 K read as not deposited; scored at the 298 K default"
)
#: A deposited "kelvin" temperature below this value was read as °C, one from
#: it up to 100 as °F (``SampleConditions.get_temperature`` in
#: :mod:`trizod.bmrb.bmrb`).
CELSIUS_BELOW = 50


# --------------------------------------------------------------------------- #
# the 273 K placeholder
# --------------------------------------------------------------------------- #


def temperature_placeholder_rows(rows: list[dict]) -> list[tuple[str, str, str]]:
    """One row per released chain whose deposited 273 K was read as not
    deposited (``temperature_placeholder``): scored at the 298 K default."""
    return [
        (r["id"], "temperature_placeholder_rescore", TEMPERATURE_PLACEHOLDER_EVIDENCE)
        for r in sorted(rows, key=lambda r: natural_key(r["id"]))
        if r.get("temperature_placeholder") is True
    ]


# --------------------------------------------------------------------------- #
# sample conditions, from the build's BmrbEntry pickles
# --------------------------------------------------------------------------- #


def _condition_of(entry, row):
    """The sample conditions of a release row's shift table in its parsed
    ``BmrbEntry``; None when the entry has no such shift table."""
    key = (str(row["st_id"]), str(row["entity_assem_id"]), str(row["entity_id"]))
    hit = entry.get_peptide_shifts().get(key)
    if hit is None:
        return None
    return entry.conditions.get(hit[1])


def classify_conditions(cond) -> list[tuple[str, str]]:
    """``(issue, evidence)`` for one chain's sample-condition list: a pH* or pD
    reading, a temperature read as Celsius or Fahrenheit although deposited as
    kelvin (or without a unit), a pressure without a (known) unit."""
    import numpy as np

    from trizod.bmrb.bmrb import (
        HPA_AS_BAR_RANGE,
        PD_TO_PH_STAR_OFFSET,
        PRESSURE_UNITS_TO_BAR,
        _key,
    )

    out = []
    scale = cond.get_pH_scale()
    if scale in ("pH*", "pD"):
        val, unit = cond.pH
        stored = cond.get_pH()
        rule = (
            f"converted to pD − {PD_TO_PH_STAR_OFFSET:g}"
            if scale == "pD"
            else "used as is"
        )
        out.append(
            (
                "ph_scale_" + ("pd" if scale == "pD" else "ph_star"),
                f"{scale} {val} deposited (unit {unit or 'none'}), {rule}: ph "
                f"{stored:g}",
            )
        )
    if not cond.is_temperature_placeholder():
        raw, unit = cond.temperature
        fixed = cond.get_temperature()
        unfixed = cond.get_temperature(fix_outliers=False)
        num = cond.convert_val(raw)
        same = (fixed == unfixed) or (
            isinstance(fixed, float)
            and isinstance(unfixed, float)
            and np.isnan(fixed)
            and np.isnan(unfixed)
        )
        if not same and not np.isnan(num):
            kind = "celsius" if num < CELSIUS_BELOW else "fahrenheit"
            out.append(
                (
                    f"temperature_{kind}_as_kelvin",
                    f"temperature {raw} deposited with unit {unit or 'none'} "
                    f"(below 100 K, impossible), read as °{kind[0].upper()}: "
                    f"{fixed:.2f} K",
                )
            )
    pval, punit = cond.pressure
    text = str(pval if pval is not None else "").strip()
    if text and text not in (".", "?") and _key(punit) not in PRESSURE_UNITS_TO_BAR:
        what = "without a unit" if not _key(punit).strip(".?") else f"in unit {punit}"
        out.append(
            (
                "pressure_unit_missing",
                f"pressure {text} deposited {what}: pressure_bar is null "
                "(passes as ambient)",
            )
        )
    elif text and text not in (".", "?"):
        num = cond.convert_val(text)
        bar = cond.get_pressure_bar()
        if _key(punit) == "pa" and 0 < num < PRESSURE_PLACEHOLDER_PA_MAX:
            out.append(
                (
                    "pressure_placeholder_pa",
                    f"pressure {text} Pa deposited (almost certainly one "
                    f"atmosphere), stored as deposited: pressure_bar {bar:.3g}; far "
                    "below the 400 bar cap, so no tier is affected",
                )
            )
        elif _key(punit) == "bar" and HPA_AS_BAR_RANGE[0] <= num <= HPA_AS_BAR_RANGE[1]:
            out.append(
                (
                    "pressure_hpa_as_bar",
                    f"pressure {text} deposited in bar, read as hPa (one "
                    f"atmosphere): pressure_bar {bar:.4g}",
                )
            )
    return out


def condition_issues(
    rows: list[dict], pkl_dir, bmrb_dir=None, source_sha256=None
) -> list[tuple]:
    """``(chain_id, issue, evidence)`` of :func:`classify_conditions` for every
    release row, from the build's pickle cache (``bmrb_dir`` parses a missing
    or stale pickle; ``source_sha256`` maps an entry ID to the SHA-256 of its
    file where the caller has hashed it already). A chain whose entry cannot
    be read is reported as such."""
    from trizod.shifts.extract import load_entry

    by_entry = defaultdict(list)
    for r in rows:
        by_entry[str(r["entry_id"])].append(r)
    out = []
    for eid in sorted(by_entry, key=natural_key):
        try:
            entry = load_entry(
                eid, Path(pkl_dir), bmrb_dir, (source_sha256 or {}).get(eid)
            )
        except Exception as exc:  # any failure: recorded per chain, never fatal
            for r in by_entry[eid]:
                out.append((r["id"], "conditions_unread", f"{type(exc).__name__}"))
            continue
        for r in by_entry[eid]:
            cond = _condition_of(entry, r)
            if cond is None:
                out.append((r["id"], "conditions_unread", "no such shift table"))
                continue
            for issue, evidence in classify_conditions(cond):
                out.append((r["id"], issue, evidence))
    return out


# --------------------------------------------------------------------------- #
# tables finalize is given, and the reviewed table
# --------------------------------------------------------------------------- #


def _read_tsv(path) -> list[dict]:
    """The rows of a headed tab-separated table, as dicts."""
    with Path(path).open(newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


#: Classes about labelled residues: a listed chain measured with none gets no
#: known-issue row (the audit table counted residues outside the span, labelled
#: or not; release validation 2026-11-17d, G39/G43).
LABELLED_RESIDUE_CLASSES = ("outside_uniprot_span_sifts",)
CONSTRUCT_CLASS_DESCRIPTIONS = {
    "deut_uniform_2H": "uniformly 2H-labelled protein (isotope shifts not corrected)",
    "heme_spin_state_dependent": "heme protein whose shifts depend on the heme "
    "spin state",
    "nonstandard_letter_in_sequence": "the sequence holds X, U or Z",
    "nonstandard_residue": "the deposited polymer holds a non-standard residue",
    "outside_uniprot_span_sifts": "labelled residues outside the SIFTS UniProt "
    "span (tags, linkers, fusion partners)",
    "paramagnetic_definite": "paramagnetic sample",
}
CONSTRUCT_INPUT = f"{INPUTS_DIR}/construct_caveats.tsv"


def _nonstandard_positions(row) -> tuple[list[int], int]:
    """The 1-based positions of the non-standard letters of a row's sequence,
    and how many of them are scored (``mask`` true)."""
    pos = [i + 1 for i, ch in enumerate(row["sequence"]) if ch not in STANDARD]
    mask = row.get("mask") or []
    scored = sum(1 for p in pos if p - 1 < len(mask) and mask[p - 1])
    return pos, scored


def construct_caveats(
    path, rows: list[dict], residue_counts: dict[str, dict] | None = None
) -> dict:
    """The known-issue ``rows`` of an audit's construct / sample caveat table
    (``class``, ``id``): one per class and listed release chain. The evidence
    names the class, what was measured for the chain and the shipped input
    table. ``residue_counts`` (``{class: {chain: (affected, assessed)}}``;
    :mod:`trizod.dataset.construct_span` measures
    ``outside_uniprot_span_sifts``) states the affected labelled residues; a
    chain of :data:`LABELLED_RESIDUE_CLASSES` with none is listed in
    ``dropped`` (``{class: chains}``) instead."""
    rows_by_id = {r["id"]: r for r in rows}
    residue_counts = residue_counts or {}
    by_class = defaultdict(set)
    for rec in _read_tsv(path):
        if rec.get("id") in rows_by_id:
            by_class[rec.get("class", "unknown")].add(rec["id"])

    def evidence(cls, cid):
        bits = [CONSTRUCT_CLASS_DESCRIPTIONS.get(cls, cls.replace("_", " "))]
        if cls == "nonstandard_letter_in_sequence":
            pos, scored = _nonstandard_positions(rows_by_id[cid])
            bits.append(
                f"X/U/Z at position(s) {', '.join(map(str, pos[:12]))}"
                + (f", … ({len(pos)} in all)" if len(pos) > 12 else "")
                + f"; {scored} of them scored"
            )
        counts = residue_counts.get(cls)
        if counts is not None:
            if cid in counts:
                bits.append(
                    f"{counts[cid][0]} of {counts[cid][1]} labelled residues "
                    "outside the span"
                )
            else:
                bits.append("not assessed at residue level")
        bits.append(f"listed by {CONSTRUCT_INPUT}")
        return "; ".join(bits)

    def unaffected(cls, cid):
        counts = residue_counts.get(cls, {})
        return cls in LABELLED_RESIDUE_CLASSES and cid in counts and counts[cid][0] == 0

    out_rows, dropped = [], defaultdict(list)
    for cls, ids in sorted(by_class.items()):
        for cid in sorted(ids, key=natural_key):
            if unaffected(cls, cid):
                dropped[cls].append(cid)
            else:
                out_rows.append((cid, f"construct_{cls}", evidence(cls, cid)))
    return {"rows": out_rows, "dropped": dict(sorted(dropped.items()))}


#: ``physical_state`` values of a CheZOD117 chain deposited as not native.
UNFOLDED_STATES = ("denatured", "unfolded", "partially unfolded")


def chezod117_conditions(rows: list[dict]) -> list[tuple[str, str, str]]:
    """CheZOD117 chains whose sample conditions a TriZOD tier would reject:
    CheZOD117 is the external benchmark and is not filtered on conditions."""
    out = []
    for r in sorted(rows, key=lambda r: natural_key(r["id"])):
        if r["split"] != "test_chezod117":
            continue
        bits = []
        if r.get("cosolvent_evidence") is True:
            bits.append("names a perturbing cosolvent (cosolvent_evidence)")
        if r.get("is_bound") is True:
            bits.append("bound complex (is_bound)")
        if r.get("temperature_placeholder") is True:
            bits.append("273 K placeholder, re-scored at 298 K")
        if (r.get("physical_state") or "") in UNFOLDED_STATES:
            bits.append(f"physical_state {r['physical_state']}")
        if bits:
            out.append(
                (
                    r["id"],
                    "chezod117_condition",
                    "; ".join(bits) + " (CheZOD117 is not filtered on conditions)",
                )
            )
    return out


def ionic_drivers(path, rows_by_id: dict) -> list[tuple[str, str, str]]:
    """Chains whose deposited ionic strength puts them out of strict while
    their own sample components imply <= the strict cap, from the audit's
    driver log (``chain``, ``flag`` starting ``INCONSISTENT``,
    ``I_deposited_strict_M``, ``I_implied_M``, ``implied_parts``)."""
    out = []
    for rec in _read_tsv(path):
        if not str(rec.get("flag", "")).startswith("INCONSISTENT"):
            continue
        cid = rec["chain"]
        row = rows_by_id.get(cid)
        where = row["split"] if row is not None else "not released"
        out.append(
            (
                cid,
                "ionic_strength_contradicts_components",
                f"ionic strength {rec.get('I_deposited_strict_M')} M deposited, "
                f"its sample components imply {rec.get('I_implied_M')} M "
                f"({rec.get('implied_parts') or 'components'}); used as deposited, "
                f"so the chain is out of strict (split {where})",
            )
        )
    return out


def reviewed_issues(path, rows_by_id: dict) -> list[tuple[str, str, str]]:
    """The hand-reviewed known issues, each chain checked to be in the release
    (a stale entry is an error, not a silent row)."""
    out, missing = [], []
    for rec in _read_tsv(path):
        cid = rec["chain_id"]
        row = rows_by_id.get(cid)
        if row is None:
            missing.append(cid)
            continue
        out.append((cid, rec["issue"], f"{rec['evidence']} (split {row['split']})"))
    if missing:
        raise SystemExit(
            f"{path}: {missing} are not in the release Parquet; update the table"
        )
    return out


#: Where the exclusion table is, as the known-issue rows name it.
EXCLUDED_SOURCE = "trizod/dataset/data/excluded_chains.tsv of the code repository"


def excluded_chains(path, rows_by_id: dict) -> list[tuple[str, str, str]]:
    """One ``excluded_<reason>`` row per chain of the exclusion table
    (:func:`trizod.dataset.excluded.load_excluded`) that is in the release. A
    listed chain outside split ``excluded`` means the release was built without
    the table: an error. A listed chain absent from the release is skipped."""
    from trizod.dataset.excluded import load_excluded

    out, wrong = [], []
    for cid, e in sorted(
        load_excluded(path).items(), key=lambda kv: natural_key(kv[0])
    ):
        row = rows_by_id.get(cid)
        if row is None:
            continue
        if row["split"] != "excluded":
            wrong.append(f"{cid} ({row['split']})")
            continue
        out.append(
            (
                cid,
                f"excluded_{e.reason}",
                f"{e.evidence}; kept out of training ({EXCLUDED_SOURCE}, {e.date})",
            )
        )
    if wrong:
        raise SystemExit(
            f"{path}: {wrong} are on the exclusion table but not split excluded: "
            "the Parquet was built without the table"
        )
    return out


#: Where the is_bound override table is, as the known-issue rows name it.
BOUND_OVERRIDES_SOURCE = (
    "trizod/dataset/data/bound_overrides.tsv of the code repository"
)


def bound_overrides(path, rows_by_id: dict) -> list[tuple[str, str, str]]:
    """One ``is_bound_set_by_review`` row per released chain of an entry of the
    ``is_bound`` override table (:mod:`trizod.dataset.bound_overrides`). A
    chain whose ``is_bound`` differs from its entry's override means the
    release was built without the table: an error. A listed entry with no
    released chain is skipped."""
    from trizod.dataset.bound_overrides import load_bound_overrides

    table = load_bound_overrides(path)
    out, wrong = [], []
    for cid, row in sorted(rows_by_id.items(), key=lambda kv: natural_key(kv[0])):
        override = table.get(str(row["entry_id"]))
        if override is None:
            continue
        if row.get("is_bound") is not override.bound:
            wrong.append(f"{cid} (is_bound {row.get('is_bound')})")
            continue
        out.append(
            (
                cid,
                "is_bound_set_by_review",
                f"{override.reason}; is_bound set {override.is_bound} by review "
                f"({BOUND_OVERRIDES_SOURCE}) (split {row['split']})",
            )
        )
    if wrong:
        raise SystemExit(
            f"{path}: {wrong} disagree with the is_bound override table: the "
            "Parquet was built without the table"
        )
    return out


def few_scored_training(rows: list[dict]) -> list[tuple[str, str, str]]:
    """Training representatives with fewer than ``K_MIN_RELIABLE`` scored
    residues (``mask`` true)."""
    return [
        (
            r["id"],
            "few_scored_residues",
            f"training representative ({r.get('train_tier')}) with "
            f"{sum(1 for m in r['mask'] if m)} scored residues (< "
            f"{ri.K_MIN_RELIABLE})",
        )
        for r in sorted(rows, key=lambda r: natural_key(r["id"]))
        if r["split"] == "train" and sum(1 for m in r["mask"] if m) < ri.K_MIN_RELIABLE
    ]


def write_tsv(rows, path) -> Path:
    """``known_issues.tsv``: one row per (chain, issue), sorted, tab-separated
    (tabs and newlines in the evidence replaced by spaces)."""
    path = Path(path)
    seen = sorted(set(rows), key=lambda r: (natural_key(r[0]), r[1], r[2]))
    with path.open("w", newline="") as fh:
        fh.write("\t".join(KNOWN_ISSUES_COLUMNS) + "\n")
        for row in seen:
            fh.write("\t".join(" ".join(str(c).split()) for c in row) + "\n")
    return path
