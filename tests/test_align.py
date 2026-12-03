"""The one pairwise aligner (:mod:`trizod.align`): local Smith-Waterman,
BLOSUM62 with X at zero, affine gaps, Biopython's choice among equal
alignments, the exact-substring shortcut and the end trimming."""

import random

import pytest

from trizod import align as al

from ._uniprot_fixtures import ASYN, CAM, UBQ

AA = "ACDEFGHIKLMNPQRSTVWY"


def _pairs(a: str, b: str) -> list[tuple[int, int]]:
    """The dynamic programming's pairs (no exact-substring shortcut)."""
    return al._local_pairs(al.encode(a), al.encode(b))[0]


def _biopython(a: str, b: str):
    """The aligned pairs and score of Biopython's first alignment, set up as
    the aligner was before it dropped Biopython (X scored 0 against
    everything)."""
    from Bio import Align
    from Bio.Align import substitution_matrices

    matrix = substitution_matrices.load("BLOSUM62").copy()
    for letter in matrix.alphabet:
        matrix["X", letter] = matrix[letter, "X"] = 0
    aligner = Align.PairwiseAligner(mode="local")
    aligner.substitution_matrix = matrix
    aligner.open_gap_score = al.GAP_OPEN
    aligner.extend_gap_score = al.GAP_EXTEND
    scorable = ["".join(c if c in matrix.alphabet else "X" for c in s) for s in (a, b)]
    try:
        aln = aligner.align(*scorable)[0]
    except IndexError:  # nothing scores above zero
        return [], 0
    pairs = [
        (int(a0) + k, int(b0) + k)
        for (a0, a1), (b0, _) in zip(*aln.aligned)
        for k in range(a1 - a0)
    ]
    return pairs, int(aln.score)


def _tricky_pairs(rng: random.Random):
    """Pairs with many equally scoring alignments: repeats, low complexity,
    unknown residues, and a gap in one sequence right after one in the other."""

    def rnd(n, letters=AA):
        return "".join(rng.choice(letters) for _ in range(n))

    for _ in range(40):
        core, tail = rnd(rng.randint(5, 20)), rnd(rng.randint(5, 20))
        yield (
            core + "L" * rng.randint(8, 20) + tail,  # L/D score -4: two gaps win
            rnd(3) + core + "D" * rng.randint(8, 20) + tail + rnd(3),
        )
        unit = rnd(rng.randint(3, 6))
        yield unit * rng.randint(2, 4) + rnd(2), rnd(3) + unit * rng.randint(2, 6)
        yield rnd(rng.randint(3, 30), AA + "XXXXXUBZ*"), rnd(60, AA + "XXBZ")
        yield rnd(rng.randint(1, 15), "GS"), rnd(rng.randint(1, 50), "GSA")
        yield rnd(rng.randint(5, 40), "DEKR"), rnd(rng.randint(5, 60), "DEKRNQ")


# --------------------------------------------------------------------------- #
# the scores
# --------------------------------------------------------------------------- #


def test_blosum62_is_the_ncbi_table():
    matrices = pytest.importorskip("Bio.Align.substitution_matrices")
    reference = matrices.load("BLOSUM62")
    header, *rows = al.BLOSUM62.strip().splitlines()
    assert "".join(header.split()) == al.ALPHABET == reference.alphabet
    assert [[int(v) for v in row.split()[1:]] for row in rows] == [
        [int(reference[a, b]) for b in reference.alphabet] for a in reference.alphabet
    ]


def test_x_scores_zero_and_every_amino_acid_most_against_itself():
    x = al.ALPHABET.index("X")
    assert not al.SCORES[x].any() and not al.SCORES[:, x].any()
    assert (al.SCORES == al.SCORES.T).all()
    for aa in AA:  # so an exact occurrence is the best alignment (the shortcut)
        row = al.SCORES[al.ALPHABET.index(aa)].tolist()
        assert row.count(max(row)) == 1 and max(row) == row[al.ALPHABET.index(aa)]


def test_letters_outside_the_table_score_as_x_and_case_does_not_matter():
    assert (al.encode("UOJ") == al.ALPHABET.index("X")).all()
    assert (al.encode("mkv") == al.encode("MKV")).all()


# --------------------------------------------------------------------------- #
# the alignment
# --------------------------------------------------------------------------- #


def test_a_gap_scores_open_then_extend():
    # AAAA (4 x 4) is worth bridging a 5-residue gap only if it costs
    # 11 + 4 x 1 = 15 (Biopython's open/extend), not 11 + 5 x 1 = 16 (a tie,
    # which the first best end cell, before AAAA, would resolve against it)
    got = al.local_align(UBQ + "AAAA", UBQ + "DDDDD" + "AAAA")
    assert list(got.pairs) == [(k, k) for k in range(76)] + [
        (76 + k, 81 + k) for k in range(4)
    ]


def test_equal_alignments_resolve_as_biopython_lists_them():
    # the first best end cell (row-major over the first sequence): the first copy
    assert _pairs("GSGSG", "AGSGSGSGSGA") == [(k, k + 1) for k in range(5)]
    assert _pairs("WCGNALW", "CGNALKKCGNAL") == [(k + 1, k) for k in range(5)]
    # a gap in the second sequence, then one in the first: traced back, a pair
    # first, then the first sequence's residue unpaired, then the second's
    a = "MKTAYIAKQR" + "L" * 12 + "WHEPCDFNGQ"
    b = "MKTAYIAKQR" + "D" * 12 + "WHEPCDFNGQ"
    assert _pairs(a, b) == [(k, k) for k in range(10)] + [(k, k) for k in range(22, 32)]
    assert _pairs("XXXX", "AXXA") == []  # nothing scores above zero
    assert al.local_align("XXXX", "AXXA") == al.Alignment((), 0)


def test_alignment_and_score_are_biopythons_first():
    pytest.importorskip("Bio.Align")
    for a, b in _tricky_pairs(random.Random(0)):
        pairs, score = _biopython(a, b)
        got = al.local_align(a, b)
        assert (list(got.pairs), got.score) == (pairs, score), (a, b)


def test_an_exact_fragment_aligns_as_the_dynamic_programming_would(monkeypatch):
    targets = [ASYN, "MKT" + UBQ * 3 + "GG", CAM]
    fragments = [ASYN[9:60], ASYN[:5], UBQ[10:50], UBQ, CAM[70:76], "KTKEGV"]
    shortcut = [[al.local_align(f, t) for t in targets] for f in fragments]
    monkeypatch.setattr(al, "STANDARD", frozenset())  # always align
    assert shortcut == [[al.local_align(f, t) for t in targets] for f in fragments]
    assert shortcut[2][1].pairs == tuple((k, 13 + k) for k in range(40))  # 1st copy


def test_empty_sequences_align_to_nothing():
    assert al.local_align("", UBQ) == al.local_align(UBQ, "") == al.Alignment((), 0)


# --------------------------------------------------------------------------- #
# trimming the ends
# --------------------------------------------------------------------------- #


def test_a_mismatch_dominated_end_is_trimmed():
    pairs = list(range(12))
    # a tag: G/G, S/T, S/T, then G/G and eight more identical pairs; cut up
    # to the lowest running score (-5, after the third pair)
    same = [True, False, False, True] + [True] * 8
    assert al.trim_ends(pairs, same) == pairs[3:]


def test_a_substitution_inside_never_cuts_a_flank():
    same = [True] * 6 + [False] * 4 + [True] * 6
    assert al.trim_ends(list(range(16)), same) == list(range(16))


def test_trimming_stops_after_more_than_trim_anchor_net_identical_pairs():
    # five identical end pairs before a substituted cluster are trimmed, six kept
    tail = [False] * 4 + [True] * 10
    assert al.trim_ends(list(range(19)), [True] * 5 + tail) == list(range(9, 19))
    assert al.trim_ends(list(range(20)), [True] * 6 + tail) == list(range(20))


def test_an_unknown_pair_at_an_end_is_trimmed_inside_it_is_kept():
    same = [None] + [True] * 3 + [None] + [True] * 3 + [None]
    assert al.trim_ends(list(range(9)), same) == list(range(1, 8))


def test_nothing_left_after_trimming():
    assert al.trim_ends([0, 1, 2], [False, True, False]) == []
