"""The published numbers, from constructed shifts whose scores are known.

Every chain here is built as ``predicted + d * WEIGHTS[atom]``, so the weighted
difference ``d`` the scorer must find is the input, and the expected scores are
worked out in this file, not with the scoring module's functions:

* G = (exp(-sum(min(d, 4)^2) / 8k) - e^-2) / (1 - e^-2) over the ``k`` shifts of
  a residue and its two neighbours;
* Z = the normal quantile of the chi-squared CDF of sum(min(d, 4)^2) at ``k``
  degrees of freedom (the scorer uses a closed-form approximation of it).
"""

import math

import numpy as np
import pytest
import scipy.stats

from trizod.constants import AA1TO3, BACKBONE_ATOMS
from trizod.pipeline import compute_scores
from trizod.scoring import scoring

#: POTENCI RMSD per atom type in ppm, from the CheZOD source code.
WEIGHTS = {
    "C": 0.1846,
    "CA": 0.1982,
    "CB": 0.1544,
    "HA": 0.02631,
    "H": 0.06708,
    "N": 0.4722,
    "HB": 0.02154,
}
#: Any values do: only the differences to the prediction are scored.
PREDICTED = {
    "C": 175.0,
    "CA": 55.0,
    "CB": 35.0,
    "HA": 4.3,
    "H": 8.2,
    "N": 120.0,
    "HB": 2.0,
}


class _Entry:
    id = "1"
    source_sha256 = "deposited"

    def __init__(self, seq, diffs):
        shifts = [
            (
                "1",
                "1",
                str(i + 1),
                AA1TO3[aa],
                atom,
                atom[0],
                repr(PREDICTED[atom] + d * WEIGHTS[atom]),
                "0.0",
                "1",
            )
            for i, (aa, row) in enumerate(zip(seq, diffs, strict=True))
            for atom, d in row.items()
        ]
        self._shifts = {("1", "1", "1"): (shifts, "1", "1", [])}

    def get_peptide_shifts(self):
        return self._shifts


def _predict_random_coil(seq, *args):
    """Stand-in for ``potenci.get_pred_shifts``: ``PREDICTED`` at every residue."""
    return {(i + 1, aa): dict(PREDICTED) for i, aa in enumerate(seq)}


def score(monkeypatch, seq, diffs, pH=7.0, **kwargs):
    """``compute_scores`` on a chain whose weighted differences are ``diffs``
    (one ``{atom: d}`` per residue); POTENCI predicts ``PREDICTED``."""
    monkeypatch.setattr("trizod.potenci.potenci.get_pred_shifts", _predict_random_coil)
    kwargs = {"score_types": ["zscores", "gscores"], **kwargs}
    (z, g), k, cmp_mask, offsets, _, lacs, _, _ = compute_scores(
        _Entry(seq, diffs), "1", "1", "1", seq, 0.1, pH, 298.0, **kwargs
    )
    return z, g, k, cmp_mask, offsets, lacs


def g_of(squares, k):
    return (math.exp(-squares / (8 * k)) - math.exp(-2)) / (1 - math.exp(-2))


def z_of(squares, k):
    return scipy.stats.norm.ppf(scipy.stats.chi2.cdf(squares, k))


# --------------------------------------------------------------------------- #
# G and Z of a small chain
# --------------------------------------------------------------------------- #

SEQ = "AKSTE"
#: Too short for LACS (20 residues) and for either POTENCI offset estimate, so
#: these are the differences that get scored.
DIFFS = [
    {"CA": 0.0},
    {"CA": 2.0, "N": -2.0},
    {},
    {"CA": 6.0},  # counts as 4
    {},
]


@pytest.mark.parametrize("mode", ["none", "lacs", "potenci-only", "both"])
def test_scores_of_a_small_chain(monkeypatch, mode):
    z, g, k, _, offsets, lacs = score(monkeypatch, SEQ, DIFFS, rereference_mode=mode)

    assert set(offsets.values()) == set(lacs.values()) == {0.0}
    assert list(k) == [3, 3, 3, 1, 1]
    # sums of squares over each triplet; the last residue has no shift of its own
    expected = [(8.0, 3), (8.0, 3), (24.0, 3), (16.0, 1)]
    assert g[:4] == pytest.approx([g_of(*e) for e in expected], abs=1e-12)
    assert z[:4] == pytest.approx([z_of(*e) for e in expected], abs=0.05)
    assert math.isnan(g[4]) and math.isnan(z[4])
    # the values themselves
    assert g[:4] == pytest.approx([0.672163, 0.672163, 0.268941, 0.0], abs=1e-6)
    assert z[:4] == pytest.approx([1.686813, 1.686813, 4.064288, 3.876134], abs=1e-6)


@pytest.mark.parametrize("atom", BACKBONE_ATOMS)
def test_each_shift_type_is_weighted_by_its_own_rmsd(monkeypatch, atom):
    _, g, *_ = score(monkeypatch, SEQ, [{atom: d} for d in (1.0, -1.0, 1.0, -1.0, 1.0)])
    assert g == pytest.approx([g_of(1.0, 1)] * 5)


def test_gscore_ends_of_the_scale():
    mask = np.ones((3, 7), dtype=bool)

    def gscores(d):
        diffs = np.full((3, 7), d)
        return scoring.compute_gscores(
            *scoring.convert_to_triplet_data(diffs, mask), mask
        )

    assert gscores(0.0) == pytest.approx([1.0] * 3)  # on the random coil
    assert gscores(4.0) == pytest.approx([0.0] * 3, abs=1e-12)  # at the limit
    assert gscores(40.0) == pytest.approx([0.0] * 3, abs=1e-12)  # beyond it


def test_a_residue_between_unobserved_triplets_has_no_score(monkeypatch):
    """Inside the observed range, a residue with no shift in its triplet is NaN."""
    diffs = [{"CA": 1.0}, {}, {}, {}, {"CA": 1.0}]
    z, g, k, *_ = score(monkeypatch, SEQ, diffs)
    assert list(k) == [1, 1, 0, 1, 1]
    assert math.isnan(g[2]) and math.isnan(z[2])
    assert g[[0, 1, 3, 4]] == pytest.approx([g_of(1.0, 1)] * 4)


# --------------------------------------------------------------------------- #
# offset correction and --max-offset
# --------------------------------------------------------------------------- #

LONG = "AKSTEAKSTEAK"
#: CA sits 5 sigma off, +-0.1 around it; N is in place, +-1 around zero.
OFFSET_DIFFS = [
    {"CA": 5.0 + 0.1 * (-1) ** i, "N": 1.0 * (-1) ** i} for i in range(len(LONG))
]
#: Sum of squares of one residue after the CA offset, N only, and uncorrected.
CORRECTED, N_ONLY = 1.01, 1.0


def test_offset_is_subtracted_before_scoring(monkeypatch):
    _, g, k, cmp_mask, offsets, _ = score(monkeypatch, LONG, OFFSET_DIFFS)
    assert offsets["CA"] == pytest.approx(5.0, abs=1e-9)
    assert all(offsets[a] == 0.0 for a in BACKBONE_ATOMS if a != "CA")
    assert cmp_mask.sum() == 2 * len(LONG)
    assert list(k) == [4, *[6] * 10, 4]
    assert g == pytest.approx([g_of(CORRECTED, 2)] * len(LONG), abs=1e-9)


def test_without_offset_correction_the_raw_differences_are_scored(monkeypatch):
    _, g, _, _, offsets, _ = score(
        monkeypatch, LONG, OFFSET_DIFFS, offset_correction=False
    )
    assert set(offsets.values()) == {0.0}
    # 4.9 and 5.1 both count as 4
    assert g == pytest.approx([g_of(16.0 + N_ONLY, 2)] * len(LONG), abs=1e-9)


def test_max_offset_rejects_the_offset(monkeypatch):
    """Without ``--reject-shift-type-only`` the offset turns NaN, which the
    post-filter reads as "drop the chain"; mask and scores stay."""
    _, g, k, cmp_mask, offsets, _ = score(
        monkeypatch, LONG, OFFSET_DIFFS, max_offset=3.0
    )
    assert [a for a in BACKBONE_ATOMS if math.isnan(offsets[a])] == ["CA"]
    assert cmp_mask.sum() == 2 * len(LONG)
    assert list(k) == [4, *[6] * 10, 4]
    assert g == pytest.approx([g_of(CORRECTED, 2)] * len(LONG), abs=1e-9)


def test_reject_shift_type_only_masks_the_rejected_type(monkeypatch):
    _, g, k, cmp_mask, offsets, _ = score(
        monkeypatch, LONG, OFFSET_DIFFS, max_offset=3.0, reject_shift_type_only=True
    )
    assert [a for a in BACKBONE_ATOMS if math.isnan(offsets[a])] == ["CA"]
    assert not cmp_mask[:, BACKBONE_ATOMS.index("CA")].any()
    assert cmp_mask[:, BACKBONE_ATOMS.index("N")].all()
    assert list(k) == [2, *[3] * 10, 2]
    assert g == pytest.approx([g_of(N_ONLY, 1)] * len(LONG), abs=1e-9)


def test_a_negative_offset_is_rejected_by_its_size(monkeypatch):
    diffs = [{"CA": -row["CA"], "N": row["N"]} for row in OFFSET_DIFFS]
    *_, offsets, _ = score(monkeypatch, LONG, diffs, max_offset=3.0)
    assert math.isnan(offsets["CA"])


def test_an_offset_at_the_limit_is_kept(monkeypatch):
    *_, offsets, _ = score(monkeypatch, LONG, OFFSET_DIFFS)
    limit = offsets["CA"]
    *_, offsets, _ = score(monkeypatch, LONG, OFFSET_DIFFS, max_offset=limit)
    assert offsets["CA"] == limit
    below = np.nextafter(limit, 0.0)
    *_, offsets, _ = score(monkeypatch, LONG, OFFSET_DIFFS, max_offset=below)
    assert math.isnan(offsets["CA"])


def test_a_chain_with_every_shift_type_rejected_has_no_scores(monkeypatch):
    diffs = [{"CA": row["CA"]} for row in OFFSET_DIFFS]
    z, g, k, cmp_mask, _, _ = score(
        monkeypatch, LONG, diffs, max_offset=3.0, reject_shift_type_only=True
    )
    assert not cmp_mask.any()
    assert np.isnan(z).all() and np.isnan(g).all() and np.isnan(k).all()


# --------------------------------------------------------------------------- #
# the scored-shift cache
# --------------------------------------------------------------------------- #


def test_cached_shifts_are_reused_for_the_same_inputs_only(monkeypatch, tmp_path):
    for sub in ("wSCS", "potenci"):
        (tmp_path / sub).mkdir()
    computed = []
    real = scoring.get_offset_corrected_shifts

    def counting(*args, **kwargs):
        computed.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(scoring, "get_offset_corrected_shifts", counting)

    def run(**kwargs):
        return score(monkeypatch, LONG, OFFSET_DIFFS, cache_dir=tmp_path, **kwargs)

    first = run()
    cached = run()
    assert len(computed) == 1
    for a, b in zip(first[:4], cached[:4], strict=True):
        np.testing.assert_array_equal(a, b)
    assert first[4:] == cached[4:]

    # what was measured survives the cache: CA and N, too few residues for LACS
    entry = _Entry(LONG, OFFSET_DIFFS)
    args = (entry, "1", "1", "1", LONG, 0.1, 7.0, 298.0)
    assert compute_scores(*args, cache_dir=tmp_path)[6:] == (("CA", "N"), ())
    assert len(computed) == 1

    run(pH=6.0)  # the same chain under other conditions
    assert len(computed) == 2
    run(pH=6.0)
    run()  # both are kept
    assert len(computed) == 2
    assert len(list((tmp_path / "wSCS").iterdir())) == 2


def test_the_potenci_cache_keeps_the_ph_correction_apart(tmp_path):
    """A prediction made without the pH correction is no hit for a caller
    that wants it, and the other way round."""
    from trizod import cache

    (tmp_path / "potenci").mkdir()
    plain = {(2, "A"): {"CA": 52.0}}
    cache.save_potenci_cache(tmp_path, "AAA", 298.0, 7.0, 0.1, plain, use_ph_corr=False)
    args = (tmp_path, "AAA", 298.0, 7.0, 0.1)
    assert cache.load_potenci_cache(*args, use_ph_corr=True) is None
    assert cache.load_potenci_cache(*args, use_ph_corr=False) == plain


def test_the_ph_correction_rule_is_part_of_potenci(monkeypatch):
    """Whether the scorer asks POTENCI for its pH correction is decided in
    trizod/potenci, which both cache versions hash: a change of that rule
    misses tmp/potenci and tmp/wSCS."""
    from trizod.potenci import potenci

    assert potenci.uses_ph_corr(7.0) is False
    assert potenci.uses_ph_corr(6.99) is True
    asked = []

    def predict(seq, temperature, pH, ion, use_ph_corr):
        asked.append(use_ph_corr)
        return _predict_random_coil(seq)

    monkeypatch.setattr(potenci, "uses_ph_corr", lambda pH: True)
    monkeypatch.setattr(potenci, "get_pred_shifts", predict)
    compute_scores(_Entry(SEQ, DIFFS), "1", "1", "1", SEQ, 0.1, 7.0, 298.0)
    assert asked == [True]


def test_cached_shifts_of_a_revised_file_are_not_reused(monkeypatch, tmp_path):
    """The pickle records the SHA-256 of the entry's file, and so does the key."""
    for sub in ("wSCS", "potenci"):
        (tmp_path / sub).mkdir()
    computed = []
    real = scoring.get_offset_corrected_shifts

    def counting(*args, **kwargs):
        computed.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(scoring, "get_offset_corrected_shifts", counting)
    monkeypatch.setattr("trizod.potenci.potenci.get_pred_shifts", _predict_random_coil)
    for digest in ("deposited", "deposited", "revised"):
        entry = _Entry(LONG, OFFSET_DIFFS)
        entry.source_sha256 = digest
        compute_scores(entry, "1", "1", "1", LONG, 0.1, 7.0, 298.0, cache_dir=tmp_path)
    assert len(computed) == 2


# --------------------------------------------------------------------------- #
# a shift POTENCI has no prediction for counts nowhere (CheZOD: `if shp<>None`)
# --------------------------------------------------------------------------- #


def test_a_shift_without_a_prediction_changes_nothing():
    """A deposited Pro H has no prediction. It must not enter the
    single-residue Z either, where it used to add its raw ppm value: here that
    turned Pro 7, between two strongly shifted neighbours, into an outlier and
    left its CA out of the offset estimate."""
    seq = "AKSTEKPKSTEAK"
    pro = seq.index("P")
    predicted = {
        (i + 1, aa): {
            a: v for a, v in PREDICTED.items() if not (aa == "P" and a == "H")
        }
        for i, aa in enumerate(seq)
    }

    def table(with_pro_h):
        rows = []
        for i, aa in enumerate(seq):
            d = 5.0 if abs(i - pro) == 1 else (0.1 if i == pro else 0.3 * (-1) ** i)
            atoms = ("CA",) if i == pro else ("CA", "N")
            for atom in atoms:
                value = PREDICTED[atom] + d * WEIGHTS[atom]
                rows.append(
                    (
                        "1",
                        "1",
                        str(i + 1),
                        AA1TO3[aa],
                        atom,
                        atom[0],
                        repr(value),
                        "0.0",
                        "1",
                    )
                )
        if with_pro_h:
            rows.append(("1", "1", str(pro + 1), "PRO", "H", "H", "8.2", "0.0", "1"))
        return rows

    with_h, without_h = (
        scoring.get_offset_corrected_shifts(seq, table(h), predicted, "potenci-only")
        for h in (True, False)
    )
    cmp_mask = without_h[2]
    np.testing.assert_array_equal(with_h[2], cmp_mask)
    assert not with_h[7][pro].any()  # not an outlier
    for got, want in zip(with_h[:10], without_h[:10], strict=True):
        if isinstance(want, dict):
            assert got == want
        elif want.dtype == bool:
            np.testing.assert_array_equal(got, want)
        else:
            np.testing.assert_array_equal(got[cmp_mask], want[cmp_mask])
    # the Pro H is read, only not compared
    assert set(with_h[10]) - set(without_h[10]) == {"H"}
    assert with_h[11] == without_h[11]
    # the absolute differences that are scored are 0 where nothing is compared
    assert not with_h[1][~cmp_mask].any() and not with_h[6][~cmp_mask].any()
