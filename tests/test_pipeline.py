"""Pipeline tests for Phase 2 (removal of the global ``bmrb_entries``).

Proves that ``create_peptide_dataframe`` and ``compute_scores_row`` receive the
BMRB entries by explicit argument (not a module global), and that the entries
payload is picklable — i.e. serializable to a pandarallel worker.

The scoring step is exercised with a *serial* ``apply`` here on purpose: running
the BLAS-heavy LACS solve inside a forked pandarallel worker from within the
pytest process (which has already loaded scipy/BLAS) segfaults on macOS
(fork + Accelerate/OpenBLAS is not fork-safe). The real multiprocessing path is
covered end-to-end by ``tests/test_smoke.py::test_emit_str_smoke`` (clean
subprocess). This test targets the Phase-2 contract: explicit passing + picklability.
"""

import pickle

import numpy as np
import pytest

import trizod.trizod as trizod_mod
from tests._stubs import prefilter_tier
from tests.conftest import BMRB_DIR, requires_bmrb_data
from trizod.pipeline import load_bmrb_entries

TWO_IDS = ["4493", "6968"]


@requires_bmrb_data
def test_entries_passed_explicitly_and_scored(tmp_path):
    bmrb_files = {
        i: BMRB_DIR / f"bmr{i}" / f"bmr{i}_3.str"
        for i in TWO_IDS
        if (BMRB_DIR / f"bmr{i}" / f"bmr{i}_3.str").exists()
    }
    if len(bmrb_files) < 2:
        pytest.skip("need two BMRB entries on disk")

    from pandarallel import pandarallel

    pandarallel.initialize(verbose=0, nb_workers=1)

    entries, failed = load_bmrb_entries(bmrb_files, cache_dir=None)
    assert not failed

    # The entries payload that pandarallel would pickle to a worker must be
    # serializable (this is what makes explicit passing viable under fork/spawn).
    assert len(pickle.loads(pickle.dumps(entries))) == len(entries)

    tier = trizod_mod.filter_defaults.loc["unfiltered"]
    # create_peptide_dataframe hands each row its own entry (not a global).
    df = trizod_mod.create_peptide_dataframe(
        entries,
        perturbing_cosolvents=tier["perturbing-cosolvents"],
        keywords=tier["keywords-blacklist"],
    )
    assert len(df) > 0
    assert df["seq"].notna().any(), "fill_row_data did not populate sequences"
    # each worker got its rows' entries, and none travelled back
    assert "entry" not in df.columns

    df = prefilter_tier(
        df,
        "unfiltered",
        keywords=tier["keywords-blacklist"],
        perturbing_cosolvents=tier["perturbing-cosolvents"],
    )
    assert df["pass_pre"].any(), "no peptide passed the unfiltered prefilter"

    cache_dir = tmp_path / "cache"
    for sub in ("wSCS", "potenci"):
        (cache_dir / sub).mkdir(parents=True)

    # Serial apply (no fork): proves compute_scores_row reads the explicit
    # `bmrb_entries` argument rather than a module global.
    df = df.apply(
        trizod_mod.compute_scores_row,
        axis=1,
        score_types=["zscores", "gscores"],
        cache_dir=cache_dir,
        bmrb_entries=entries,
    )
    scored = df[df["pass_pre"]]
    has_scores = scored["zscores"].apply(lambda x: isinstance(x, np.ndarray))
    assert has_scores.any(), "no scores computed via explicitly-passed entries"

    # ... and the same from the entries the rows carry, as the CLI scores
    rows = df.drop(columns=["zscores", "gscores"])
    by_row = trizod_mod._with_entries(rows, entries, rows=rows["pass_pre"]).apply(
        trizod_mod.compute_scores_row,
        axis=1,
        score_types=["zscores", "gscores"],
        cache_dir=cache_dir,
    )
    assert "entry" not in by_row.columns
    for got, want in zip(by_row["gscores"], df["gscores"], strict=True):
        np.testing.assert_array_equal(got, want)
