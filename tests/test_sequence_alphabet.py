"""The sequence alphabet of a parsed entity (release audit D15, 2026-11-17).

A deposited ``_Entity.Polymer_seq_one_letter_code`` may carry characters that
are not residue letters: bmr50015 ends in the translation-stop symbol ``*``,
bmr52376 in an apostrophe (a typo). Neither is a residue, and both reached the
released sequence (and the UdonPred views) verbatim, where a
protein-language-model tokenizer may reject them. The parser now

* strips a TRAILING run of non-letters, before any per-residue array is built,
  so the sequence and every per-residue array lose that terminal position
  together (no shift of either entry references it: bmr50015's last shift is on
  residue 105 of 106, bmr52376's on residue 77 of 78); and
* maps an INTERNAL non-letter to ``X``, one for one, which keeps the residue
  numbering. The 2026-11-11 snapshot holds one, a ``-`` in bmr53341, an entry
  without assigned shifts.

The shifts index the ``_Entity_comp_index`` loop (``Comp_index_ID``), not the
one-letter code. Where the two disagree, the comp index is the sequence
(source-check N3): bmr50010's one-letter code carries a His at 248 that its
249-residue comp index and every shift lack. Where they agree on every
standard residue (a modified residue is X or its parent letter in the code),
the one-letter code is kept.
"""

import string

import pynmrstar
import pytest

import trizod.bmrb.bmrb as bmrb
from tests.conftest import BMRB_DIR, requires_bmrb_data

_ENTITY_SF = """\
save_entity_1
   _Entity.Sf_category                 entity
   _Entity.Sf_framecode                entity_1
   _Entity.Entry_ID                    1
   _Entity.ID                          1
   _Entity.Name                        test
   _Entity.Type                        polymer
   _Entity.Polymer_type                polypeptide(L)
   _Entity.Polymer_seq_one_letter_code
;
{seq}
;
save_
"""


def _seq(seq):
    sf = pynmrstar.Saveframe.from_string(_ENTITY_SF.format(seq=seq))
    return bmrb.Entity(sf).seq


@pytest.mark.parametrize(
    ("deposited", "parsed"),
    [
        ("LKGELRSGC*", "LKGELRSGC"),  # bmr50015: a stop codon
        ("HLVLRLRGG'", "HLVLRLRGG"),  # bmr52376: an apostrophe
        ("MKAG*'", "MKAG"),  # a trailing run
        ("MKAG*\n", "MKAG"),  # line breaks are not residues
    ],
)
def test_a_trailing_non_letter_is_stripped(deposited, parsed):
    assert _seq(deposited) == parsed


@pytest.mark.parametrize(
    ("deposited", "parsed"),
    [
        ("RGNQHDVPVIPLDVVD-AAS", "RGNQHDVPVIPLDVVDXAAS"),  # bmr53341
        ("MA*GS", "MAXGS"),
        ("MA1GS", "MAXGS"),
        ("*MAGS", "XMAGS"),  # leading: numbering is kept
        ("MA-*GS*", "MAXXGS"),
    ],
)
def test_an_internal_non_letter_becomes_x_keeping_the_numbering(deposited, parsed):
    seq = _seq(deposited)
    assert seq == parsed
    assert seq.find("GS") == deposited.find("GS")


def test_letters_are_kept_upper_cased():
    # X, U (selenocysteine) and Z (Glx) are deposited letters and stay as they are
    assert _seq("mkXUZa") == "MKXUZA"


def test_line_breaks_and_blanks_are_not_residues():
    assert _seq("MKT AYI\nAKQR") == "MKTAYIAKQR"


def test_a_sequence_of_non_letters_only_is_none():
    assert _seq("*") is None


@requires_bmrb_data
@pytest.mark.parametrize(
    ("entry_id", "length", "tail", "last_shift_seq_id"),
    [("50015", 105, "LKGELRSGC", 105), ("52376", 77, "HLVLRLRGG", 77)],
)
def test_deposited_entries_lose_only_the_unshifted_terminal_position(
    entry_id, length, tail, last_shift_seq_id
):
    entry_dir = BMRB_DIR / f"bmr{entry_id}"
    if not entry_dir.exists():
        pytest.skip(f"BMRB {entry_id} not available in BMRB_DIR")
    entry = bmrb.BmrbEntry(entry_id, entry_dir)
    seq = entry.entities["1"].seq
    assert len(seq) == length and seq.endswith(tail)
    assert set(seq) <= set(string.ascii_uppercase)
    # no shift references the stripped position: the per-residue arrays are
    # built over the stripped sequence and keep every shift
    (key,) = [k for k in entry.get_peptide_shifts() if k[2] == "1"][:1]
    shifts = entry.get_peptide_shifts()[key][0]
    assert max(int(s[2]) for s in shifts) == last_shift_seq_id <= length
    arr, mask = bmrb.get_valid_bbshifts(shifts, seq)
    assert arr.shape[0] == len(seq) and mask.shape[0] == len(seq)


# --------------------------------------------------------------------------- #
# one-letter code against the comp index (source-check N3)
# --------------------------------------------------------------------------- #

_COMP_INDEX = """\
   loop_
      _Entity_comp_index.ID
      _Entity_comp_index.Auth_seq_ID
      _Entity_comp_index.Comp_ID
      _Entity_comp_index.Comp_label
      _Entity_comp_index.Entry_ID
      _Entity_comp_index.Entity_ID

{rows}
   stop_
"""


def _entity(seq, comps, ids=None):
    """An entity with the one-letter code ``seq`` (None: not deposited) and
    the comp index ``comps`` (IDs 1..n unless ``ids`` given)."""
    ids = ids or range(1, len(comps) + 1)
    rows = "\n".join(f"      {i}   .   {c}   .   1   1" for i, c in zip(ids, comps))
    text = _ENTITY_SF.format(seq=seq if seq is not None else ".")
    if seq is None:
        text = text.replace(";\n.\n;", ".")
    text = text.replace("save_\n", _COMP_INDEX.format(rows=rows) + "save_\n")
    return bmrb.Entity(pynmrstar.Saveframe.from_string(text))


def test_the_comp_index_wins_over_an_extra_letter():
    # bmr50010: ...GSHGC in the code, GLY SER GLY CYS in the comp index
    assert _entity("GSHGC", ["GLY", "SER", "GLY", "CYS"]).seq == "GSGC"


def test_the_comp_index_wins_over_a_wrong_letter():
    # bmr27587: eight letters of the code differ from the comp index
    assert _entity("MAKV", ["MET", "LYS", "LYS", "VAL"]).seq == "MKKV"


def test_a_cap_in_the_comp_index_keeps_the_numbering_of_the_shifts():
    # bmr52460: an N-terminal ACE is residue 1 of the comp index, not in the code
    assert _entity("MKV", ["ACE", "MET", "LYS", "VAL"]).seq == "XMKV"


def test_without_a_one_letter_code_the_comp_index_is_the_sequence():
    # bmr6524, 6526, 18689: no code deposited, shifts on the comp index
    assert _entity(None, ["MET", "LYS", "SEP"]).seq == "MKX"


@pytest.mark.parametrize(
    ("seq", "comps", "parsed"),
    [
        ("MKXV", ["MET", "LYS", "SEP", "VAL"], "MKXV"),  # X for a modified residue
        ("MKSV", ["MET", "LYS", "SEP", "VAL"], "MKSV"),  # its parent letter (25082)
        ("LKGC*", ["LEU", "LYS", "GLY", "CYS", "X"], "LKGC"),  # bmr50015
        ("XYXY", ["ACE", "TYR", "ACE", "TYR", "NME"], "XYXY"),  # a C-terminal cap
    ],
)
def test_a_code_that_agrees_on_every_standard_residue_is_kept(seq, comps, parsed):
    assert _entity(seq, comps).seq == parsed


def test_a_comp_index_that_is_not_numbered_1_to_n_is_not_used():
    assert _entity("MKV", ["MET", "GLY", "VAL"], ids=[1, 2, 4]).seq == "MKV"


@requires_bmrb_data
def test_bmr50010_has_the_sequence_of_its_shifts():
    entry_dir = BMRB_DIR / "bmr50010"
    if not entry_dir.exists():
        pytest.skip("BMRB 50010 not available in BMRB_DIR")
    entry = bmrb.BmrbEntry("50010", entry_dir)
    seq = entry.entities["1"].seq
    assert len(seq) == 249 and seq.endswith("DELYKGSGC")
    (key,) = [k for k in entry.get_peptide_shifts() if k[2] == "1"]
    assert bmrb.get_valid_bbshifts(entry.get_peptide_shifts()[key][0], seq) is not None
