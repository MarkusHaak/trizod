"""Import-smoke for the trizod.figures subpackage (the CheZOD helpers).

The scripts that use them need large gitignored inputs, so importing and a few
pure functions are what can be checked here. No matplotlib is needed.
"""


def test_chezod_helpers_import():
    from trizod.figures.chezod import (
        classify,
        load_chezod,
        load_trizod,
        summarize,
    )

    assert callable(load_chezod)
    assert callable(load_trizod)
    assert callable(summarize)
    # classify buckets (pearson, mae) pairs into the four agreement categories.
    assert classify(0.95, 0.5) == "agree"
    assert classify(0.95, 1.5) == "offset_shift"
    assert classify(0.5, 0.5) == "low_variance"
    assert classify(0.5, 2.0) == "genuine"


def test_stats_returns_the_aligned_residues():
    """stats() returns the residues it compared, so the figures need no second alignment
    (Fig. 3c: largest |dZ| per entry; Suppl. Fig. S17d: the per-residue profile)."""
    import numpy as np

    from trizod.figures.chezod import stats

    cz = {"seq": "ACDEFGHIK", "z": [1.0, None, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]}
    # the TriZOD record starts one residue earlier: CheZOD residue k is record residue k + 1
    rec = {
        "seq": "MACDEFGHIK",
        "z": [0.0, 1.5, 2.0, 3.0, 4.0, 5.0, None, 7.0, 8.0, 9.5],
        "off": 0.0,
    }
    s = stats(cz, [rec])
    assert s["rec"] is rec
    assert s["pos"].tolist() == [1, 3, 4, 5, 7, 8, 9]  # 1-based CheZOD numbering
    assert s["cz"].tolist() == [1.0, 3.0, 4.0, 5.0, 7.0, 8.0, 9.0]
    assert s["tz"].tolist() == [1.5, 3.0, 4.0, 5.0, 7.0, 8.0, 9.5]
    assert s["n"] == 7
    assert s["max_abs_err"] == 0.5
    assert np.isclose(s["mae"], 1.0 / 7)
    # fewer than 5 compared residues: no statistics
    assert stats({"seq": "ACDE", "z": [1.0, 2.0, 3.0, 4.0]}, [rec]) is None


def test_stats_returns_none_when_there_is_no_record_to_compare():
    """No TriZOD record means nothing to compare, as for too few residues: None."""
    from trizod.figures.chezod import stats

    assert stats({"seq": "ACDEFGHIK", "z": [1.0] * 9}, []) is None


def test_best_counts_identical_residues():
    """best() takes the record with the most identical aligned residues (not the
    longest unbroken stretch) and the offset most of them share."""
    from trizod.figures.chezod import best, diagonal

    cz = {"seq": "ACDEFGHIKLMNPQRSTVWY"}
    stretch = {"seq": "ACDEFGHIKL"}  # 10 identical, unbroken
    mutant = {"seq": "GSACDEFGHWKLMNPQWSTVWY"}  # 18 identical, two substitutions
    rec, off = best(cz, [stretch, mutant])
    assert rec is mutant and off == 2
    assert best(cz, [stretch, dict(stretch)])[0] is stretch  # ties: the first record
    # the offset most pairs share; a tie goes to the one of the longest run
    pairs = [(0, 0), (1, 1), (2, 2), (4, 4), (5, 5), (6, 6)]
    pairs += [(i, i + 2) for i in range(7, 13)]
    assert diagonal(pairs) == 2
    assert diagonal(pairs[:6] + pairs[7:]) == 0
    assert diagonal([]) == 0
