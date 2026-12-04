"""The one pairwise sequence aligner of the code base.

Local Smith-Waterman with affine gaps (Gotoh), BLOSUM62, gap open 11 / extend
1, in numpy. Of the equally scoring alignments it returns the one Biopython's
``PairwiseAligner`` (mode "local") lists first, so the choice among ties is
fixed and testable. An unknown residue (``X``, or a letter outside BLOSUM62's
alphabet such as U or O) scores zero against everything: neither for nor
against an alignment.

:func:`local_align` returns the aligned residue pairs and the score; each user
applies its own rules on top:

* ``trizod.bmrb.uniprot_map`` -- chain to a UniProt sequence (trims the
  mismatch-dominated ends, :func:`trim_ends`);
* ``trizod.bmrb.xref_sources`` -- chain to a PDB chain's SEQRES, for the SIFTS
  accession (identical residues, a modified residue X on its parent letter);
* ``trizod.dataset.construct_span`` -- chain to SEQRES, for the residues
  outside the SIFTS UniProt span;
* ``scripts/validation/threshold_calibration/xray/01_map_and_label.py`` --
  chain to UniProt, for the X-ray calibration labels;
* ``trizod.figures.chezod`` -- CheZOD1325 sequence to TriZOD record, for the
  CheZOD reproduction (identical pairs, the offset most of them share).

Outside the hashed scoring sources (``provenance``): changing it never
invalidates a scoring cache.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Score of a gap's first position (Biopython's ``open_gap_score``) ...
GAP_OPEN = -11
#: ... and of each further one (``extend_gap_score``): k positions score -10 - k.
GAP_EXTEND = -1
#: BLOSUM62 as NCBI distributes it (Biopython's ``substitution_matrices``
#: "BLOSUM62"). The alignment scores X as 0 against everything (:data:`SCORES`).
BLOSUM62 = """
   A  R  N  D  C  Q  E  G  H  I  L  K  M  F  P  S  T  W  Y  V  B  Z  X  *
A  4 -1 -2 -2  0 -1 -1  0 -2 -1 -1 -1 -1 -2 -1  1  0 -3 -2  0 -2 -1  0 -4
R -1  5  0 -2 -3  1  0 -2  0 -3 -2  2 -1 -3 -2 -1 -1 -3 -2 -3 -1  0 -1 -4
N -2  0  6  1 -3  0  0  0  1 -3 -3  0 -2 -3 -2  1  0 -4 -2 -3  3  0 -1 -4
D -2 -2  1  6 -3  0  2 -1 -1 -3 -4 -1 -3 -3 -1  0 -1 -4 -3 -3  4  1 -1 -4
C  0 -3 -3 -3  9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1 -3 -3 -2 -4
Q -1  1  0  0 -3  5  2 -2  0 -3 -2  1  0 -3 -1  0 -1 -2 -1 -2  0  3 -1 -4
E -1  0  0  2 -4  2  5 -2  0 -3 -3  1 -2 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
G  0 -2  0 -1 -3 -2 -2  6 -2 -4 -4 -2 -3 -3 -2  0 -2 -2 -3 -3 -1 -2 -1 -4
H -2  0  1 -1 -3  0  0 -2  8 -3 -3 -1 -2 -1 -2 -1 -2 -2  2 -3  0  0 -1 -4
I -1 -3 -3 -3 -1 -3 -3 -4 -3  4  2 -3  1  0 -3 -2 -1 -3 -1  3 -3 -3 -1 -4
L -1 -2 -3 -4 -1 -2 -3 -4 -3  2  4 -2  2  0 -3 -2 -1 -2 -1  1 -4 -3 -1 -4
K -1  2  0 -1 -3  1  1 -2 -1 -3 -2  5 -1 -3 -1  0 -1 -3 -2 -2  0  1 -1 -4
M -1 -1 -2 -3 -1  0 -2 -3 -2  1  2 -1  5  0 -2 -1 -1 -1 -1  1 -3 -1 -1 -4
F -2 -3 -3 -3 -2 -3 -3 -3 -1  0  0 -3  0  6 -4 -2 -2  1  3 -1 -3 -3 -1 -4
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4  7 -1 -1 -4 -3 -2 -2 -1 -2 -4
S  1 -1  1  0 -1  0  0  0 -1 -2 -2  0 -1 -2 -1  4  1 -3 -2 -2  0  0  0 -4
T  0 -1  0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1  1  5 -2 -2  0 -1 -1  0 -4
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1  1 -4 -3 -2 11  2 -3 -4 -3 -2 -4
Y -2 -2 -2 -3 -2 -1 -2 -3  2 -1 -1 -2 -1  3 -3 -2 -2  2  7 -1 -3 -2 -1 -4
V  0 -3 -3 -3 -1 -2 -2 -3 -3  3  1 -2  1 -1 -2 -2  0 -3 -1  4 -3 -2 -1 -4
B -2 -1  3  4 -3  0  1 -1  0 -3 -4  0 -3 -3 -2  0 -1 -4 -3 -3  4  1 -1 -4
Z -1  0  0  1 -3  3  4 -2  0 -3 -3  1 -1 -3 -1  0 -1 -3 -2 -2  1  4 -1 -4
X  0 -1 -1 -1 -2 -1 -1 -1 -1 -1 -1 -1 -1 -1 -2  0  0 -2 -1 -1 -1 -1 -1 -4
* -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4 -4  1
"""

_HEADER, *_ROWS = BLOSUM62.strip().splitlines()
#: The letters of :data:`BLOSUM62`; any other (U, O, J, ...) scores as X.
ALPHABET = "".join(_HEADER.split())
#: The substitution scores the alignment uses: BLOSUM62 with X at 0.
SCORES = np.array([row.split()[1:] for row in _ROWS], dtype=np.int32)
_X = ALPHABET.index("X")
SCORES[_X, :] = SCORES[:, _X] = 0  # X: unknown, neither for nor against
_CODE = np.full(256, _X, dtype=np.intp)
_CODE[np.frombuffer(ALPHABET.encode(), dtype=np.uint8)] = np.arange(len(ALPHABET))
#: The 20 amino acids: each scores higher against itself than against any letter.
STANDARD = frozenset("ACDEFGHIKLMNPQRSTVWY")
#: Score of a gap state that does not exist (Biopython: ``-DBL_MAX``).
_NONE = -(2**30)

#: Score of a different residue pair when an alignment's ends are trimmed
#: (an identical pair scores +1): a lone substitution inside costs three matches.
TRIM_MISMATCH = -3
#: Trimming from an end stops once the run has more than this many net
#: identical pairs.
TRIM_ANCHOR = 5


@dataclass(frozen=True)
class Alignment:
    """The best local alignment of ``a`` on ``b``: the aligned residue pairs
    ``(i, j)`` (0-based, both increasing; a residue in a gap is in none) and
    the alignment's score. No pair when nothing scores above zero."""

    pairs: tuple[tuple[int, int], ...]
    score: int


def encode(seq: str) -> np.ndarray:
    """Row/column of :data:`SCORES` for each letter (case-insensitive;
    unknown letters: X)."""
    return _CODE[np.frombuffer(seq.upper().encode("ascii", "replace"), dtype=np.uint8)]


def local_align(a: str, b: str) -> Alignment:
    """The best local alignment of ``a`` on ``b`` (letters case-insensitive).

    ``a`` made of the 20 amino acids only and found in ``b`` aligns to its
    first exact occurrence without the dynamic programming: as each of them
    scores more against itself than against any letter and a gap costs, no
    other alignment scores as much, and of the equal occurrences Biopython
    lists the first."""
    a, b = a.upper(), b.upper()
    if not a or not b:
        return Alignment((), 0)
    if STANDARD.issuperset(a) and (start := b.find(a)) >= 0:
        codes = encode(a)
        return Alignment(
            tuple((k, start + k) for k in range(len(a))),
            int(SCORES[codes, codes].sum()),
        )
    pairs, score = _local_pairs(encode(a), encode(b))
    return Alignment(tuple(pairs), score)


def _local_pairs(a: np.ndarray, b: np.ndarray) -> tuple[list[tuple[int, int]], int]:
    """The aligned pairs ``(i, j)`` of the best local alignment of the encoded
    sequences ``a`` and ``b``, and its score; no pair if nothing scores above
    zero.

    Gotoh's three states, as Biopython's ``PairwiseAligner`` (mode "local")
    computes them: ``h`` ends in a pair, ``v`` with a residue of ``a`` unpaired,
    ``w`` with one of ``b`` unpaired; one gap may follow the other at the cost
    of opening it. A pair state at or below zero starts afresh, a gap state at
    or below zero does not exist. Of the equally scoring alignments, the one
    Biopython lists first: it ends at the first best cell in row-major order
    (smallest ``i``, then smallest ``j``) and is traced back preferring ``h``,
    then ``v``, then ``w``. Row by row over ``a``; the in-row gap state is a
    running maximum over the column the gap opened after (exact: as extending
    scores below zero, a gap state cut at zero never rises above it again).
    Memory: 12 bytes per cell (the largest v0.4.2 chain-to-UniProt pair,
    218 x 35,213 residues: 92 MB).
    """
    n, m = len(a), len(b)
    profile = SCORES[:, b]  # residue k of the alphabet against every residue of b
    ramp = GAP_EXTEND * np.arange(m + 1, dtype=np.int32)
    h = np.zeros((n + 1, m + 1), dtype=np.int32)
    v = np.full((n + 1, m + 1), _NONE, dtype=np.int32)
    w = np.full((n + 1, m + 1), _NONE, dtype=np.int32)
    diag = np.empty(m, dtype=np.int32)
    tmp = np.empty(m + 1, dtype=np.int32)
    best, end = 0, (0, 0)
    for i in range(1, n + 1):
        h0, v0, w0, h1, v1, w1 = h[i - 1], v[i - 1], w[i - 1], h[i], v[i], w[i]
        # a[i - 1] paired with b[j - 1], after any state at (i - 1, j - 1)
        np.maximum(h0[:-1], v0[:-1], out=diag)
        np.maximum(diag, w0[:-1], out=diag)
        np.add(diag, profile[a[i - 1]], out=h1[1:])
        np.maximum(h1, 0, out=h1)
        # a[i - 1] unpaired, after (i - 1, j)
        np.maximum(h0, w0, out=v1)
        v1 += GAP_OPEN
        np.add(v0, GAP_EXTEND, out=tmp)
        np.maximum(v1, tmp, out=v1)
        v1[v1 <= 0] = _NONE
        # b[j - 1] unpaired, after (i, j - 1): the gap opened after a column k < j
        np.maximum(h1, v1, out=tmp)
        tmp += GAP_OPEN
        tmp -= ramp
        np.maximum.accumulate(tmp, out=tmp)
        np.add(tmp[:-1], ramp[:-1], out=w1[1:])
        w1[w1 <= 0] = _NONE
        top = int(h1.max())
        if top > best:
            best, end = top, (i, int(h1.argmax()))
    if not best:
        return [], 0
    # trace back: the first state (h, v, w) that gives the score reached
    (i, j), state, pairs = end, "h", []
    while state != "h" or h[i, j]:  # h at zero: started afresh, (i, j) unpaired
        if state == "h":
            i, j = i - 1, j - 1
            pairs.append((i, j))
            came = (h[i, j], v[i, j], w[i, j])
            state = "hvw"[came.index(max(came))]
        elif state == "v":
            score, i = v[i, j], i - 1
            came = (h[i, j] + GAP_OPEN, v[i, j] + GAP_EXTEND, w[i, j] + GAP_OPEN)
            state = "hvw"[came.index(score)]
        else:
            score, j = w[i, j], j - 1
            came = (h[i, j] + GAP_OPEN, v[i, j] + GAP_OPEN, w[i, j] + GAP_EXTEND)
            state = "hvw"[came.index(score)]
    return pairs[::-1], best


def _end_cut(scores: list[int]) -> int:
    """How many pairs to drop from this end: up to the lowest running score
    reached before the run first exceeds :data:`TRIM_ANCHOR`."""
    run = low = cut = 0
    for i, score in enumerate(scores):
        run += score
        if run > TRIM_ANCHOR:
            break
        if run <= low:
            low, cut = run, i + 1
    return cut


def trim_ends(pairs: Sequence, same: Sequence[bool | None]) -> list:
    """``pairs`` without their mismatch-dominated ends.

    ``same[k]`` says whether pair ``k`` holds the same residue (True, +1), a
    different one (False, :data:`TRIM_MISMATCH`) or cannot tell (None, 0: an
    unknown residue). From each end, the pairs up to the lowest running score
    reached before the run first has more than :data:`TRIM_ANCHOR` net
    identical pairs are dropped: a tag the local alignment ran into with a few
    chance matches is cut, a substituted cluster inside (a grafted loop) never
    cuts off a flank."""
    scores = [0 if s is None else 1 if s else TRIM_MISMATCH for s in same]
    start, end = _end_cut(scores), len(scores) - _end_cut(scores[::-1])
    return list(pairs[start:end]) if start < end else []
