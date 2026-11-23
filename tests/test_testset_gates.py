"""The pinned TriZOD test set never shrinks silently (dataset release 0.4.1).

TriZOD-test is a fixed list of chains. A pinned chain that no longer qualifies
stops the test-set step with an error that says the test set needs a new
version (e.g. TriZOD-test v1.1); nothing is set aside quietly. Three gates:

* every pinned sequence resolves against the strict pool;
* no pinned chain meets the leakage criterion (>= 30 % identity over >= 80 % of
  either chain, >= 27 bits, either search direction) against a CheZOD117
  sequence, released or original (19481_1_1_1 contained CheZOD117 19482 as an
  exact 91-residue substring);
* no two pinned chains are near-duplicates (>= 50 % identity over >= 80 % of
  either chain: 6439_1_1_1 inside 6440_1_1_1).
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import pytest

from trizod.dataset import mmseqs as mm
from trizod.dataset import testset
from trizod.dataset.release_info import TEST_SET_NAME
from trizod.io.fasta import read_fasta, write_fasta

requires_mmseqs = pytest.mark.skipif(
    shutil.which("mmseqs") is None, reason="mmseqs binary not found in PATH"
)

AA = "ACDEFGHIKLMNPQRSTVWY"


def _rand(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(AA) for _ in range(n))


def _mutate(seq: str, every: int) -> str:
    """Substitute every ``every``-th residue (identity 1 - 1/every)."""
    s = list(seq)
    for i in range(0, len(s), every):
        s[i] = AA[(AA.index(s[i]) + 7) % len(AA)]
    return "".join(s)


def _hit(a: str, b: str, pident: float = 90.0) -> mm.LeakageHit:
    return mm.LeakageHit(a, b, pident, 1e-20, 80.0, 0.9, 1.0, 100, 90)


# --------------------------------------------------------------------------- #
# the gate itself (no mmseqs)
# --------------------------------------------------------------------------- #


def test_the_next_test_set_version_bumps_the_minor_number():
    assert testset.next_test_set_name("TriZOD-test v1.0") == "TriZOD-test v1.1"
    assert testset.next_test_set_name("TriZOD-test v1.9") == "TriZOD-test v1.10"
    assert testset.next_test_set_name(TEST_SET_NAME) != TEST_SET_NAME


def test_no_problem_passes():
    testset.require_unchanged([])


def test_a_problem_stops_the_build_and_asks_for_a_new_version():
    with pytest.raises(testset.PinnedTestSetError) as err:
        testset.require_unchanged(["1_1_1_1: something"])
    msg = str(err.value)
    assert "1_1_1_1: something" in msg
    assert TEST_SET_NAME in msg
    assert testset.next_test_set_name(TEST_SET_NAME) in msg


def test_a_pinned_sequence_outside_the_strict_pool_is_a_problem():
    strict = {"100_1_1_1": "AAAA"}
    tolerant = {**strict, "200_1_1_1": "CCCC"}
    pinned = {"100_1_1_1": "AAAA", "200_1_1_1": "CCCC", "300_1_1_1": "GGGG"}
    _, info = testset.resolve_pinned_testset(
        pinned, strict, tier_pools={"strict": strict, "tolerant": tolerant}
    )
    problems = testset.unresolved_problems(info, pinned, "strict")
    assert len(problems) == 2
    assert "200_1_1_1" in problems[0] and "strict" in problems[0]
    assert "300_1_1_1" in problems[1]
    with pytest.raises(testset.PinnedTestSetError, match="200_1_1_1"):
        testset.require_unchanged(problems)


def test_a_fully_resolved_pin_has_no_problem():
    pool = {"100_1_1_1": "AAAA", "50_1_1_1": "CCCC"}
    pinned = {"100_1_1_1": "AAAA", "999_1_1_1": "CCCC"}  # 999 -> 50: a rename
    _, info = testset.resolve_pinned_testset(pinned, pool)
    assert testset.unresolved_problems(info, pinned, "strict") == []


def test_a_chezod117_overlap_is_a_problem_naming_both_chains():
    (problem,) = testset.chezod117_problems([_hit("19481_1_1_1", "19482_1_1_1")])
    assert "19481_1_1_1" in problem and "19482_1_1_1" in problem


def test_a_chain_overlapping_several_chezod117_sequences_is_one_problem():
    # the released CheZOD117 chain and its original SETH sequence both hit
    hits = [
        _hit("19481_1_1_1", "19482", pident=99.0),
        _hit("19481_1_1_1", "19482_1_1_1", pident=100.0),
        _hit("19481_1_1_1", "19482_1_1_1", pident=95.0),  # a weaker alignment
    ]
    (problem,) = testset.chezod117_problems(hits)
    assert "19482_1_1_1" in problem and "19482" in problem.replace("19482_1_1_1", "")


def test_a_within_test_pair_is_a_problem_naming_both_chains():
    (problem,) = testset.within_test_problems([_hit("6439_1_1_1", "6440_1_1_1")])
    assert "6439_1_1_1" in problem and "6440_1_1_1" in problem


def test_a_within_test_pair_states_each_chains_own_coverage():
    # reported with the longer chain first: the coverages follow the names
    hit = mm.LeakageHit(
        "6440_1_1_1", "6439_1_1_1", 100.0, 1e-50, 239.0, 0.45, 1.0, 258, 117
    )
    (problem,) = testset.within_test_problems([hit])
    assert problem.startswith("6439_1_1_1 and 6440_1_1_1")
    assert "over 100 % / 45 % of the two chains" in problem


def test_nothing_of_the_retirement_scheme_is_left():
    for name in (
        "RETIRE_TIER",
        "RETIRED_FASTA",
        "retire_dropped",
        "retire_chains",
        "select_within_test_duplicates",
        "load_test_retirements",
        "match_test_retirements",
        "TEST_RETIREMENTS_TSV",
        "SHARED_CONSTRUCT",
    ):
        assert not hasattr(testset, name), name
    assert not (
        Path(testset.__file__).parent / "data" / "test_retirements.tsv"
    ).exists()


def test_the_cli_has_no_retire_options(capsys):
    with pytest.raises(SystemExit):
        testset.main(["--help"])
    help_text = capsys.readouterr().out
    assert "--retire" not in help_text
    assert "--redraw" in help_text and "--resolve-tier" in help_text


# --------------------------------------------------------------------------- #
# the test-set step end to end (mmseqs)
# --------------------------------------------------------------------------- #

OVERLAP_RELEASED = "19481_1_1_1"  # contains a released CheZOD117 chain
OVERLAP_ORIGINAL = "34813_1_1_1"  # a homologue of an original-only sequence
LONG, SHORT = "6440_1_1_1", "6439_1_1_1"  # SHORT is a substring of LONG
NEAR_A, NEAR_B = "15603_1_1_1", "51949_1_1_1"  # ~88 % identity, 136 vs 168 aa
DISTANT = "7000_1_1_1"  # ~45 % identity to NEAR_A: no duplicate at 50 %
KEPT = "100_1_1_1"


def _chains():
    rng = random.Random(20261117)
    chezod_released = _rand(rng, 91)
    hmbdi = _rand(rng, 82)
    long_chain = _rand(rng, 258)
    near = _rand(rng, 136)
    chains = {
        KEPT: _rand(rng, 120),
        OVERLAP_RELEASED: _rand(rng, 30) + chezod_released + _rand(rng, 38),
        OVERLAP_ORIGINAL: "G" + _mutate(hmbdi, 10),
        LONG: long_chain,
        SHORT: long_chain[60:177],
        NEAR_A: near,
        NEAR_B: _mutate(near, 8) + _rand(rng, 32),
        DISTANT: "".join(
            c if i % 9 in (0, 1, 2, 3) else AA[(AA.index(c) + 5) % 20]
            for i, c in enumerate(near)
        ),
    }
    released = {"19482_1_1_1": chezod_released}
    original = {"hmbdi": hmbdi, "19482": chezod_released[2:]}
    return chains, released, original


def _setup(tmp_path: Path, pinned_ids, strict_ids=None, tolerant_extra=()):
    """A fake checkout (pin + CheZOD117) and work dir (per-tier pools).

    The pin holds ``pinned_ids``; strict holds ``strict_ids`` (default: the
    pin); moderate and tolerant hold strict plus ``tolerant_extra``."""
    chains, released, original = _chains()
    root, wd = tmp_path / "root", tmp_path / "wd"
    pin = root / "trizod" / "dataset" / "pinned" / "TriZOD_test_set.fasta"
    pin.parent.mkdir(parents=True)
    write_fasta({k: chains[k] for k in pinned_ids}, pin)
    strict_ids = pinned_ids if strict_ids is None else strict_ids
    pools = {
        "strict": list(strict_ids),
        "moderate": [*strict_ids, *tolerant_extra],
        "tolerant": [*strict_ids, *tolerant_extra],
    }
    for tier, ids in pools.items():
        d = wd / "final_dataset" / tier
        d.mkdir(parents=True)
        write_fasta({k: chains[k] for k in ids}, d / f"{tier}.fasta")
    ext = root / "data" / "external"
    (ext / "chezod117").mkdir(parents=True)
    write_fasta(released, ext / "chezod117" / "CheZOD117_test_set.fasta")
    (ext / "chezod" / "seth_github").mkdir(parents=True)
    write_fasta(
        original, ext / "chezod" / "seth_github" / "CheZOD117_test_set_sequences.fasta"
    )
    return root, wd, chains


def _run(root, wd):
    testset.main(["--work-dir", str(wd), "--root", str(root)])


CLEAN = (KEPT, LONG, NEAR_B, DISTANT)


@requires_mmseqs
def test_a_clean_pin_passes_and_is_written_whole(tmp_path):
    root, wd, chains = _setup(tmp_path, CLEAN)
    _run(root, wd)
    out = wd / "testset"
    assert read_fasta(out / "TriZOD_test_set.fasta") == {k: chains[k] for k in CLEAN}
    assert sorted(p.name for p in out.glob("*.fasta")) == ["TriZOD_test_set.fasta"]
    summary = json.loads((out / "build_test_set_summary.json").read_text())
    assert summary["test_set_size"] == len(CLEAN)
    assert summary["dropped"] == []
    assert summary["chezod117_overlaps"] == []
    assert summary["within_test_pairs"] == []
    assert not any("retire" in key for key in summary)


@requires_mmseqs
def test_the_labels_table_has_no_status_or_reason(tmp_path):
    root, wd, _ = _setup(tmp_path, CLEAN)
    _run(root, wd)
    rows = [
        ln.rstrip("\n").split("\t")
        for ln in (wd / "testset" / "TriZOD_test_set_labels.tsv").open()
    ]
    assert rows[0] == ["test_id", "pinned_id", "substituted", "label_tier", "length"]
    assert {r[0] for r in rows[1:]} == set(CLEAN)


@requires_mmseqs
def test_a_pinned_chain_that_left_strict_stops_the_build(tmp_path):
    # NEAR_B is still tolerant, but no longer strict: formerly retired as
    # not_strict, now an error -- the test set needs a new version.
    strict = [k for k in CLEAN if k != NEAR_B]
    root, wd, _ = _setup(tmp_path, CLEAN, strict_ids=strict, tolerant_extra=[NEAR_B])
    with pytest.raises(SystemExit) as err:
        _run(root, wd)
    msg = str(err.value)
    assert NEAR_B in msg and "strict" in msg
    assert testset.next_test_set_name(TEST_SET_NAME) in msg
    assert not (wd / "testset" / "TriZOD_test_set.fasta").exists()


@requires_mmseqs
def test_a_pinned_sequence_in_no_pool_stops_the_build(tmp_path):
    # e.g. a withdrawn entry with no live twin: no longer dropped silently
    strict = [k for k in CLEAN if k != DISTANT]
    root, wd, _ = _setup(tmp_path, CLEAN, strict_ids=strict)
    with pytest.raises(SystemExit, match=DISTANT):
        _run(root, wd)


@requires_mmseqs
def test_a_stale_test_set_is_removed_when_the_gate_fails(tmp_path):
    strict = [k for k in CLEAN if k != DISTANT]
    root, wd, _ = _setup(tmp_path, CLEAN, strict_ids=strict)
    out = wd / "testset"
    out.mkdir(parents=True)
    for name in (
        "TriZOD_test_set.fasta",
        "TriZOD_test_set_labels.tsv",
        "build_test_set_summary.json",
    ):
        (out / name).write_text("stale\n")
    with pytest.raises(SystemExit):
        _run(root, wd)
    assert not (out / "TriZOD_test_set.fasta").exists()
    assert not (out / "TriZOD_test_set_labels.tsv").exists()
    assert not (out / "build_test_set_summary.json").exists()


@requires_mmseqs
@pytest.mark.parametrize(
    ("chain", "chezod"),
    [(OVERLAP_RELEASED, "19482"), (OVERLAP_ORIGINAL, "hmbdi")],
    ids=["released", "original_only"],
)
def test_a_pinned_chain_overlapping_chezod117_stops_the_build(tmp_path, chain, chezod):
    # an ORIGINAL CheZOD117 sequence that is no release chain counts too
    root, wd, _ = _setup(tmp_path, (*CLEAN, chain))
    with pytest.raises(SystemExit) as err:
        _run(root, wd)
    msg = str(err.value)
    assert chain in msg and chezod in msg and "CheZOD117" in msg
    assert testset.next_test_set_name(TEST_SET_NAME) in msg


@requires_mmseqs
@pytest.mark.parametrize(
    ("added", "partner"),
    [(SHORT, LONG), (NEAR_A, NEAR_B)],
    ids=["substring", "near_duplicate"],
)
def test_a_within_test_duplicate_pair_stops_the_build(tmp_path, added, partner):
    root, wd, _ = _setup(tmp_path, (*CLEAN, added))
    with pytest.raises(SystemExit) as err:
        _run(root, wd)
    msg = str(err.value)
    assert added in msg and partner in msg
    assert testset.next_test_set_name(TEST_SET_NAME) in msg


@requires_mmseqs
def test_every_problem_is_reported_at_once(tmp_path):
    strict = [k for k in (*CLEAN, OVERLAP_RELEASED, SHORT) if k != DISTANT]
    root, wd, _ = _setup(tmp_path, (*CLEAN, OVERLAP_RELEASED, SHORT), strict)
    with pytest.raises(SystemExit) as err:
        _run(root, wd)
    msg = str(err.value)
    for chain in (DISTANT, OVERLAP_RELEASED, SHORT):
        assert chain in msg


@requires_mmseqs
def test_the_checks_need_the_original_chezod117_sequences(tmp_path):
    root, wd, _ = _setup(tmp_path, CLEAN)
    (
        root
        / "data"
        / "external"
        / "chezod"
        / "seth_github"
        / "CheZOD117_test_set_sequences.fasta"
    ).unlink()
    with pytest.raises(SystemExit, match="CheZOD117"):
        _run(root, wd)
