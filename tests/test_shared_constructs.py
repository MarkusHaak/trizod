"""The E26 criterion: a test chain that shares a construct with training once
expression tags are set aside (release validation 2026-11-17c).

A test chain meets the criterion when, after removing the expression tags of
both chains, an identical run of >= 30 residues with a training chain covers
>= 50 % of the test chain's scored residues. Such a chain is no valid test
chain; since the test set is a fixed list (dataset release 0.4.1), meeting it
is an error, never a quiet removal from the test set.
"""

from __future__ import annotations

import random

import pytest

from trizod.dataset import shared_constructs as sc


def _rand(n: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ADEFIKLMNQRSTVWY") for _ in range(n))


# --------------------------------------------------------------------------- #
# tag stripping
# --------------------------------------------------------------------------- #


def test_riken_flanks_are_stripped_and_positions_kept():
    core = _rand(40, 1)
    s = sc.strip_expression_tags(sc.RIKEN_N + core + sc.RIKEN_C)
    assert s.seq == core
    assert s.tags == ("RIKEN-N", "RIKEN-C")
    assert s.positions == tuple(range(7, 47))


def test_an_n_terminal_his_tag_and_thrombin_site_are_stripped():
    core = _rand(50, 2)
    s = sc.strip_expression_tags("MGSSHHHHHHSSGLVPRGSH" + core)
    assert s.seq == "H" + core
    assert s.tags == ("N-His", "N-thrombin")


def test_a_c_terminal_his_tag_and_its_linker_are_stripped():
    core = _rand(50, 3)
    s = sc.strip_expression_tags(core + "LEHHHHHH")
    assert s.seq == core and s.tags == ("C-His",)


def test_a_gb1_fusion_is_stripped():
    # pinned test chain 52047_1_1_1: GB1 ("KLALNGK" variant) + N-myc TAD
    seq = (
        "GAMAQYKLALNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTETSDLEFDSLQPSF"
        "YPDEDDFYFGGPDSTPPGEDIWKKFELLPTP"
    )
    s = sc.strip_expression_tags(seq)
    assert "GB1" in s.tags
    # from 4 residues before the first GB1 strand to the end of its last
    assert s.seq == "GA" + "TSDLEFDSLQPSFYPDEDDFYFGGPDSTPPGEDIWKKFELLPTP"
    assert all(seq[p] == c for p, c in zip(s.positions, s.seq))


def test_an_untagged_sequence_is_unchanged():
    core = _rand(60, 4)
    s = sc.strip_expression_tags(core)
    assert s.seq == core and s.tags == () and s.positions == tuple(range(60))


def test_longest_identical_run():
    assert sc.longest_identical_run("XXABCDEYY", "QABCDEQ") == (5, 2, 1)
    assert sc.longest_identical_run("AAAA", "CCCC") == (0, 0, 0)


# --------------------------------------------------------------------------- #
# the criterion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("run", "coverage", "meets"),
    [(30, 0.5, True), (83, 0.519, True), (29, 0.9, False), (37, 0.137, False)],
)
def test_the_criterion(run, coverage, meets):
    assert sc.RUN_MIN == 30 and sc.COVERAGE_MIN == 0.5
    assert sc.meets_criterion(run, coverage) is meets


def test_coverage_counts_scored_residues_of_the_deposited_test_chain():
    shared = _rand(40, 5)
    test_seq = sc.RIKEN_N + shared + _rand(30, 6) + sc.RIKEN_C
    train_seq = "MHHHHHHLVPRGS" + shared + _rand(20, 7)
    # 60 scored residues, 30 of them inside the shared 40-residue run
    mask = [False] * len(test_seq)
    for i in range(7, 37):
        mask[i] = True
    for i in range(47, 77):
        mask[i] = True
    rv = sc.review_pair("T", test_seq, mask, "R", train_seq, "identical_run")
    assert rv.run >= 40 and rv.test_scored == 60 and rv.scored_in_run == 30
    assert rv.coverage == pytest.approx(0.5) and rv.outcome == sc.FAIL
    assert rv.test_tags == "RIKEN-N,RIKEN-C" and rv.training_tags == "N-His,N-thrombin"
    mask[7] = False  # 29 of 59: below half
    assert sc.review_pair("T", test_seq, mask, "R", train_seq, "x").outcome == sc.KEEP


def test_every_identical_run_is_tested_not_only_the_longest():
    """A shared unscored 60-mer and a shared, fully scored 35-mer: the 35-mer
    holds 35 of the 64 scored residues (55 %), so the criterion is met."""
    long_run, short_run = _rand(60, 30), _rand(35, 31)
    test_seq = long_run + "W" + short_run + _rand(29, 32)
    train_seq = long_run + "P" + _rand(15, 33) + "P" + short_run
    mask = [False] * 61 + [True] * 64
    rv = sc.review_pair("T", test_seq, mask, "R", train_seq, "identical_run")
    assert (rv.run, rv.scored_in_run, rv.test_scored) == (35, 35, 64)
    assert rv.outcome == sc.FAIL


def test_identical_runs_are_the_maximal_shared_runs():
    a, b = "XXABCDEYYKLMNQ", "ABCDEZZKLMNQW"
    long_runs = [r for r in sc.identical_runs(a, b) if r[0] >= 4]
    assert long_runs == [(5, 2, 0), (5, 9, 7)]
    assert max(r[0] for r in sc.identical_runs(a, b)) == 5


def test_the_scan_finds_every_run_hidden_behind_tags():
    shared = _rand(35, 8)
    test = {
        "T1": (sc.RIKEN_N + shared + sc.RIKEN_C, [True] * 48),
        "T2": (_rand(80, 9), [True] * 80),
    }
    training = {"R1": "MHHHHHHENLYFQG" + shared, "R2": _rand(90, 10)}
    rows = sc.review(test, training, extra_pairs=[("T2", "R2"), ("T9", "R1")])
    got = {(r.test_id, r.training_id): (r.source, r.outcome) for r in rows}
    assert got == {
        ("T1", "R1"): ("identical_run", sc.FAIL),
        ("T2", "R2"): ("tag_stripped_homology", "keep"),
    }


# --------------------------------------------------------------------------- #
# the committed review
# --------------------------------------------------------------------------- #


def test_the_committed_review_has_no_pair_meeting_the_criterion():
    rows = sc.read_review()
    assert rows, "the committed review is empty"
    for r in rows:
        meets = sc.meets_criterion(int(r["run"]), float(r["coverage"]))
        assert (r["outcome"] == sc.FAIL) is meets, r
        assert r["outcome"] == sc.KEEP, r
    s = sc.summary(rows)
    assert s["failing"] == []
    # 7070_1_1_1, the one chain the criterion caught (decision 2026-11-17), is
    # no TriZOD test chain: the TriZOD test set is the v0.4.0 test set
    assert "7070_1_1_1" not in {r["test_id"] for r in rows}
    assert s["tag_stripped_homology"]["pairs"] >= 30


def _release_row(cid, seq, split, mask=None):
    return {
        "id": cid,
        "sequence": seq,
        "mask": mask or [True] * len(seq),
        "split": split,
    }


def _pair():
    """A test chain whose 40-residue run with a training chain holds 40 of its
    50 scored residues: it meets the criterion."""
    shared = _rand(40, 11)
    test_seq, train_seq = shared + _rand(10, 12), "MHHHHHH" + shared
    mask = [True] * 50
    rv = sc.review_pair("T", test_seq, mask, "R", train_seq, "identical_run")
    release = [
        _release_row("T", test_seq, "test_trizod", mask),
        _release_row("R", train_seq, "train"),
    ]
    return rv, release


def test_check_review_accepts_a_pair_below_the_criterion():
    # a 40-residue run, but only 10 of the 70 scored residues lie in it
    shared = _rand(40, 11)
    test_seq, train_seq = shared + _rand(60, 12), "MHHHHHH" + shared
    mask = [False] * 30 + [True] * 70
    rv = sc.review_pair("T", test_seq, mask, "R", train_seq, "identical_run")
    assert rv.outcome == sc.KEEP
    release = [
        _release_row("T", test_seq, "test_trizod", mask),
        _release_row("R", train_seq, "train"),
    ]
    assert sc.check_review([rv.row()], release) == []


def test_a_test_chain_meeting_the_criterion_stops_the_release():
    rv, release = _pair()
    assert rv.outcome == sc.FAIL
    problems = sc.check_review([rv.row()], release)
    assert len(problems) == 1
    assert "T shares a construct with training R" in problems[0]
    assert "new version" in problems[0]


def test_check_review_flags_a_stale_row():
    rv, release = _pair()
    not_test = [_release_row("T", release[0]["sequence"], "train"), release[1]]
    assert any(
        "reviewed test chain, but split train" in p
        for p in sc.check_review([rv.row()], not_test)
    )
    other_seq = [release[0], _release_row("R", _rand(60, 13), "train")]
    assert any("differs" in p for p in sc.check_review([rv.row()], other_seq))


def test_check_review_flags_a_pair_the_review_lacks():
    _, release = _pair()
    problems = sc.check_review([], release)
    assert len(problems) == 1
    assert "T ~ R" in problems[0] and "does not list" in problems[0]
