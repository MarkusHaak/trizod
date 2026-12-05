#!/usr/bin/env python3
"""Build the committed fixture for tests/test_chezod_equality.py.

Selects CheZOD1325 entries that (a) have a TriZOD potenci-only record whose
sequence EXACTLY matches CheZOD's, (b) reproduce the published Z-scores with a
comfortable margin (per-residue max|diff| <= SELECT_TOL over mutually-valid
positions), and (c) have enough comparable residues. Writes a small reference
file with the CheZOD sequence + published Z-scores per entry so the test does
not need the large gitignored allscores file.

Inputs (gitignored): data/external/chezod/protein_nmr_1325/{allseqs1325.txt,
allscores1325newest.txt}; data/interim/chezod_verification/repro_baseline.json
(TriZOD potenci-only scores for the CheZOD subset).
Output (committed): tests/reference/chezod_zscores_subset.json.

Run: uv run python scripts/validation/build_chezod_test_subset.py
"""

from __future__ import annotations

import json

from trizod import paths
from trizod.figures.chezod import NA, load_chezod

CHEZOD = paths.EXT_CHEZOD_1325
BASELINE = paths.INTERIM_CHEZOD_VERIFICATION / "repro_baseline.json"
BMRB = paths.RAW_BMRB
OUT = paths.ROOT / "tests" / "reference" / "chezod_zscores_subset.json"

SELECT_TOL = 0.03  # margin below the test's atol=0.1
MIN_VALID = 20
TARGET = 30


def load_baseline():
    """TriZOD potenci-only records per BMRB entry ID: sequence and Z-scores (None =
    unscored)."""
    by = {}
    with BASELINE.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            by.setdefault(str(r["entryID"]), []).append(
                {"seq": r["seq"] or "", "z": r["zscores"] or []}
            )
    return by


def main():
    """Select up to TARGET entries in BMRB ID order and write the fixture."""
    chez, base = load_chezod(CHEZOD), load_baseline()
    selected = {}
    for eid in sorted(chez, key=int):
        if not (BMRB / f"bmr{eid}").is_dir():
            continue  # test must be able to parse it
        cz = chez[eid]
        exact = [r for r in base.get(eid, []) if r["seq"] == cz["seq"]]
        if not exact:
            continue
        rec = exact[0]
        diffs = [
            abs(rec["z"][i] - cv)
            for i, cv in enumerate(cz["z"])
            if cv is not None and i < len(rec["z"]) and rec["z"][i] is not None
        ]
        if len(diffs) < MIN_VALID or max(diffs) > SELECT_TOL:
            continue
        # the fixture keeps CheZOD's 999 sentinels
        z = [NA if v is None else v for v in cz["z"]]
        selected[eid] = {"seq": cz["seq"], "zscores": z}
        if len(selected) >= TARGET:
            break

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(selected, indent=1))
    print(f"selected {len(selected)} entries -> {OUT}")
    print("ids:", " ".join(selected))


if __name__ == "__main__":
    main()
