"""Per-chain overlap with the CheZOD sets (release audit E23, 2026-11-17).

Every released chain carries three flags, ``chezod117_overlap``,
``chezod1325_overlap`` and ``chezod1174_overlap``: whether its sequence meets
the leakage criterion (>= 30 % identity over >= 80 % of either chain, >= 27
bits, either search direction) against any sequence of the set. They let a
benchmark against SETH, ODiNPred or ADOPT use the subset clean of the
predictor's own training set.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from tests._mmseqs_helpers import rand_seq, requires_mmseqs, write_chezod117
from trizod.dataset import chezod_overlap as co
from trizod.io.fasta import write_fasta


def test_the_three_sets_and_their_columns():
    assert co.CHEZOD_SETS == ("chezod117", "chezod1325", "chezod1174")
    assert co.overlap_column("chezod1325") == "chezod1325_overlap"


def _write_sets(root: Path, chezod117, original, c1325, c1174):
    paths = write_chezod117(root, chezod117, original)
    write_fasta(c1174, paths.chezod1174)
    paths.chezod1325_txt.parent.mkdir(parents=True)
    paths.chezod1325_txt.write_text("".join(f"{k} {v}\n" for k, v in c1325.items()))


def test_the_sets_are_read_from_the_external_files(tmp_path):
    _write_sets(
        tmp_path,
        {"19482_1_1_1": "MKV" * 20},
        {"hmbdi": "GHC" * 20},
        {"26672": "QSY" * 20},
        {"dss1": "PEN" * 20},
    )
    sets = co.load_chezod_sets(root=tmp_path)
    # CheZOD117 is the released chains plus the original sequences
    assert sets["chezod117"] == {"19482_1_1_1": "MKV" * 20, "hmbdi": "GHC" * 20}
    assert sets["chezod1325"] == {"26672": "QSY" * 20}
    assert sets["chezod1174"] == {"dss1": "PEN" * 20}


def test_a_missing_set_is_an_error(tmp_path):
    with pytest.raises(SystemExit, match="CheZOD"):
        co.load_chezod_sets(root=tmp_path)


@pytest.mark.parametrize(
    "original_seq", ["GHC" * 20, "MKV" * 20], ids=["other_sequence", "same_sequence"]
)
def test_an_id_in_both_chezod117_files_is_an_error(tmp_path, original_seq):
    """No ID may be in both the released and the original CheZOD117 FASTA, as in
    the combined leakage-target file of the redundancy step: merged, one
    sequence would replace the other without notice."""
    _write_sets(
        tmp_path,
        {"19482": "MKV" * 20},
        {"19482": original_seq},
        {"26672": "QSY" * 20},
        {"dss1": "PEN" * 20},
    )
    with pytest.raises(
        SystemExit,
        match=r"test-set ID collision: 19482 in both CheZOD117_test_set\.fasta and "
        r"CheZOD117_test_set_sequences\.fasta",
    ):
        co.load_chezod_sets(root=tmp_path)


def test_an_id_twice_in_one_chezod117_file_is_an_error(tmp_path):
    """Nor may an ID repeat within one file, as in the combined leakage-target
    file: read as a dict, the last record would replace the first."""
    _write_sets(
        tmp_path,
        {"19482": "MKV" * 20},
        {"hmbdi": "GHC" * 20},
        {"26672": "QSY" * 20},
        {"dss1": "PEN" * 20},
    )
    released = co.resolve_paths(root=tmp_path).chezod117
    with released.open("a") as fh:
        fh.write(">19482\n" + "GHC" * 20 + "\n")
    with pytest.raises(
        SystemExit,
        match=r"test-set ID collision: 19482 repeated in CheZOD117_test_set\.fasta",
    ):
        co.load_chezod_sets(root=tmp_path)


@requires_mmseqs
def test_overlapping_chains_are_flagged_identical_sequences_alike(tmp_path):
    rng = random.Random(1325)
    chezod = rand_seq(rng, 90)
    chains = {
        "1_1_1_1": rand_seq(rng, 25) + chezod + rand_seq(rng, 30),  # contains it
        "2_1_1_1": chezod[5:70],  # a fragment of it
        "3_1_1_1": rand_seq(rng, 120),  # unrelated
    }
    chains["4_1_1_1"] = chains["2_1_1_1"]  # same sequence, another chain
    got = co.overlapping_chains(chains, {"c1": chezod}, tmp_path / "work")
    assert got == {"1_1_1_1", "2_1_1_1", "4_1_1_1"}


@requires_mmseqs
def test_overlaps_of_every_set(tmp_path):
    rng = random.Random(117)
    a, b = rand_seq(rng, 80), rand_seq(rng, 80)
    chains = {"1_1_1_1": a, "2_1_1_1": b, "3_1_1_1": rand_seq(rng, 80)}
    sets = {"chezod117": {"x": a}, "chezod1325": {"y": a, "z": b}, "chezod1174": {}}
    got = co.chezod_overlaps(chains, sets, tmp_path / "work")
    assert got == {
        "chezod117": {"1_1_1_1"},
        "chezod1325": {"1_1_1_1", "2_1_1_1"},
        "chezod1174": set(),
    }
