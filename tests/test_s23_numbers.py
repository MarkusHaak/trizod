"""Fast checks of the membrane-mimetic rows of Supplementary Fig. S23 (c, d), their macros
(``scripts/manuscript/s23_numbers.py``) and the free/bound profiles of Supplementary
Fig. S27 (``supp_s27_bound_profiles.py``).

No release data are needed: the tests cover the pair rules, the drawing and the macro
writer on toy inputs. The full runs need the release and are done by hand
(``scripts/figures/paper/README.md``).
"""

import re

import numpy as np
import pandas as pd
import pytest

from tests.conftest import import_script


@pytest.fixture(scope="module")
def s23():
    pytest.importorskip("matplotlib")
    return import_script("scripts/figures/paper", "supp_s23_bound_trend")


def _toy_chains():
    # one sequence group: M1, M2 with a mimetic (entries 1, 2), F1, F2 without (entries 1,
    # 3) and the bound chain B (entry 4, with a mimetic)
    return pd.DataFrame({
        "id": ["M1", "M2", "F1", "F2", "B"], "entry_id": ["1", "2", "1", "3", "4"],
        "is_bound": [False, False, False, False, True],
        "membrane": [True, True, False, False, True],
        "sequence_group": ["s"] * 5, "sequence_group_size": [5] * 5,
    })  # fmt: skip


def test_membrane_candidates(s23):
    cand = s23.membrane_candidates(_toy_chains())
    pairs = set(zip(cand.a, cand.b))
    # with (a) against without (b); same-entry pairs (M1-F1) and bound chains never pair
    assert pairs == {("M1", "F2"), ("M2", "F1"), ("M2", "F2")}
    assert set(cand.kind) == {"mf"}


def test_membrane_pairs_orientation(s23):
    """Delta G = G_ref - G_oth is G without minus G with the mimetic."""
    cand = s23.membrane_candidates(_toy_chains())
    o = s23.fb.orient(cand.copy())
    assert (o.ref == o.b).all() and (o.oth == o.a).all()
    assert not o.ff_flip.any()


def test_otherwise_nonnative(s23):
    df = pd.DataFrame({
        "physical_state": ["native", "slas micelle-bound", "slas micelle-bound", "denatured",
                           None, None, None],
        "membrane_mimetic_sample": [True, True, False, True, False, False, True],
        "cosolvent_evidence": [False, False, False, False, True, False, False],
        "pressure_bar": [1.0, 1.0, 1.0, 1.0, 1.0, 2000.0, np.nan],
        "sample_state_evidence": [None, None, None, None, None, None, "solid"],
    })  # fmt: skip
    got = s23.otherwise_nonnative(df).tolist()
    # a micelle state is the mimetic itself only in a chain with one
    assert got == [False, False, True, True, True, True, True]


def _part(rng, n):
    bins = s23_bins()
    est = {f"{side}{k}": (0.02, 0.01, 0.03) for side in ("more", "less", "diff") for k in range(len(bins))}  # fmt: skip
    est["mean"] = est["small"] = (0.02, 0.01, 0.03)
    return {"est": est, "seq": pd.DataFrame({"mean": rng.normal(0.02, 0.2, n)})}


def s23_bins():
    return list(zip((0.1, 0.3, 0.5, 0.7), (0.3, 0.5, 0.7, 1.0)))


def test_bound_trend_two_rows(s23):
    """S23 with the membrane row: two keys, six axes, every bin drawn in both rows."""
    rng = np.random.default_rng(0)
    assert s23_bins() == s23.BINS
    R = {"bins": s23.BINS, "bf": _part(rng, 400), "ff": _part(rng, 300),
         "n_more": 3, "n_less": 1}  # fmt: skip
    Rm = {"bins": s23.BINS, "mf": _part(rng, 15), "n_more": 2, "n_less": 1}
    fig = s23.draw(R, Rm)
    assert len(fig.axes) == 6  # a, its net change, b; c, its net change, d
    assert fig.get_size_inches()[1] / s23.sp.MM == pytest.approx(2 * s23.ROW_H)
    for i in (0, 3):
        assert len(fig.axes[i].patches) == 2 * len(s23.BINS)
    assert len(fig.axes[5].patches) == 15  # one bar per sequence of d
    keys = [t.get_text() for t in fig.texts if "ordered" in t.get_text()]
    assert keys == ["more ordered when bound", "less ordered when bound",
                    "more ordered with the mimetic", "less ordered with the mimetic"]  # fmt: skip
    one = s23.draw(R)  # without the membrane row: the figure of 58 mm
    assert len(one.axes) == 3


def test_membrane_macros():
    pytest.importorskip("matplotlib")
    mn = import_script("scripts/manuscript", "s23_numbers")
    seq = pd.DataFrame(
        {"mean": [0.5, 0.2, 0.0, -0.3], "clu": ["c1", "c1", "c2", "c3"]},
        index=["s1", "s2", "s3", "s4"],
    )
    Rm = {
        "mf": {"seq": seq, "n_pairs": 6, "n_clu": 3, "median": 0.1,
               "est": {"mean": (0.1, -0.04, 0.24), "small": (0.5, 0.31, 0.72)}},
        "funnel": {"sequences": (1166, 870), "candidates": (900, 100),
                   "both_otherwise_native": (400, 50), "conditions_matched": (60, 20),
                   "min_matched_residues": (6, 4)},
        "chains": {"membrane": 1166, "membrane_unbound": 990, "membrane_seqs": 870},
        "n_more": 2, "n_less": 1,
    }  # fmt: skip
    R = {"ff": {"seq": pd.DataFrame(index=["s2", "x"])},
         "funnel": {"candidates": (3440, 696), "partner_and_native": (2351, 597),
                    "conditions_matched": (1171, 489)}}  # fmt: skip
    tex = mn.build(Rm, R, 0.1).tex("s23_numbers.py", "unit test")
    line = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}  % ")
    got = dict(m.groups() for ln in tex.splitlines() if (m := line.match(ln)))
    assert got["nMimeticChains"] == "1{,}166"
    assert got["nMimeticSeqs"] == "4" and got["nMimeticCandSeqs"] == "100"
    assert got["dGMimeticLo"] == r"\ensuremath{-}0.040"
    assert got["pctMimeticSmall"] == r"50\%"
    assert got["nMimeticSeqDrop"] == "2" and got["nMimeticCluDrop"] == "1"
    assert got["nMimeticRepSeqs"] == "1"
    assert got["nMimeticChainSeqs"] == "870"
    trend = [got[f"nTrend{k}Seqs"] for k in ("Cand", "Native", "Cond")]
    assert trend == ["696", "597", "489"]


def test_funnel_counts_rows_and_sequences():
    """A funnel step counts rows and distinct sequences, of pairs (``sg``) or of chains
    (``sequence_group``)."""
    pytest.importorskip("matplotlib")
    s23 = import_script("scripts/figures/paper", "supp_s23_bound_trend")
    pairs = pd.DataFrame({"sg": ["A", "A", "B"], "a": ["c1", "c2", "c3"]})
    chains = pd.DataFrame({"id": ["c1", "c2", "c3", "c4"],
                           "sequence_group": ["A", "A", "B", "C"]})  # fmt: skip
    assert s23._n(pairs) == (3, 2)
    assert s23._n(chains) == (4, 3)
    assert s23._n(pairs.iloc[:0]) == (0, 0)


def test_s27_profile_breaks_at_a_missing_residue():
    pytest.importorskip("matplotlib")
    s27 = import_script("scripts/figures/paper", "supp_s27_bound_profiles")
    c = next(c for c in s27.fb.CASES if c.key == "ProTa")
    pos = [p for p in range(c.span[0], c.span[1] + 1) if p != 40]
    Pr = pd.DataFrame({"case": "ProTa", "uniprot_pos": np.array(pos, float),
                       "in_span": True, "aa": "E", "G_free": 0.9, "G_bound": 0.8})  # fmt: skip
    p = s27.case_profile(Pr, "ProTa")
    assert len(p) == c.span[1] - c.span[0] + 1
    assert p.set_index("uniprot_pos").G_free.isna().tolist().count(True) == 1
    assert np.isnan(p.set_index("uniprot_pos").loc[40.0, "G_bound"])


def test_s27_ordered_run():
    pytest.importorskip("matplotlib")
    s27 = import_script("scripts/figures/paper", "supp_s27_bound_profiles")
    p = pd.DataFrame({"uniprot_pos": np.arange(1.0, 11.0),
                      "G": [0.9, 0.2, 0.1, np.nan, 0.1, 0.2, 0.3, 0.9, 0.1, 0.9]})  # fmt: skip
    assert s27.ordered_run(p, "G") == (5, 7)  # the unscored residue 4 ends the run 2-3
    assert s27.ordered_run(p.assign(G=0.9), "G") is None
