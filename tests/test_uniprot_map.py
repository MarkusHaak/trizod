"""Chain-to-UniProt alignment: which accessions a chain keeps, and where each of
its residues sits in the UniProt sequence.

A deposited link is kept only if the chain's sequence matches the accession's
canonical sequence; a chain without a kept link may get one from a sequence
search, under a stricter identity. The kept accession's alignment gives every
residue its UniProt position (null for a tag or an insertion).
"""

import pytest

from trizod.bmrb import uniprot_map as um
from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xrefs as xr

from ._uniprot_fixtures import ASYN, CAM, mutate, seqs_of, uniprot_link

# The alignment itself (BLOSUM62, affine gaps, Biopython's choice among
# equals, the exact-substring shortcut, the end trimming): tests/test_align.py.

# --------------------------------------------------------------------------- #
# one alignment
# --------------------------------------------------------------------------- #


def test_a_fragment_maps_onto_its_uniprot_positions():
    m = um.align(ASYN[9:60], ASYN, "P37840")
    assert m.positions == tuple(range(10, 61))
    assert (m.identity, m.coverage, m.aligned) == (100.0, 100.0, 51)


def test_a_tag_is_unmapped_and_lowers_coverage_only():
    m = um.align("GSHM" + ASYN[9:60], ASYN)
    assert m.positions[:4] == (None,) * 4
    assert m.positions[4:] == tuple(range(10, 61))
    assert m.identity == 100.0
    assert m.coverage == pytest.approx(100 * 51 / 55)


def test_a_point_mutant_keeps_every_position():
    m = um.align(mutate(ASYN, 30, "P"), ASYN)
    assert m.positions == tuple(range(1, 141))
    assert m.identity == pytest.approx(100 * 139 / 140)
    assert m.coverage == 100.0


def test_an_insertion_is_unmapped():
    chain = ASYN[:50] + "GGSGG" + ASYN[50:]
    m = um.align(chain, ASYN)
    assert m.positions[:50] == tuple(range(1, 51))
    assert m.positions[50:55] == (None,) * 5
    assert m.positions[55:] == tuple(range(51, 141))
    # identity counts aligned pairs; the insertion lowers coverage instead
    assert m.identity == 100.0
    assert m.coverage == pytest.approx(100 * 140 / 145)


def test_a_deletion_construct_keeps_full_identity():
    # a loop deleted from the construct (as in Bcl-xL delta-loop) is the same protein
    m = um.align(ASYN[:40] + ASYN[60:], ASYN)
    assert m.positions == tuple(range(1, 41)) + tuple(range(61, 141))
    assert (m.identity, m.coverage) == (100.0, 100.0)


def test_a_tag_that_aligns_with_mismatches_is_trimmed():
    # the UniProt flank scores positively against the tag (BLOSUM62: G/G, S/T,
    # S/A), so the local alignment runs into it; mostly mismatches, so trimmed
    flank, tag = "GTTGSAP", "GSSGSSG"
    m = um.align(tag + ASYN[30:100], "MKR" + flank + ASYN[30:100])
    assert m.positions[: len(tag)] == (None,) * len(tag)
    assert m.positions[len(tag) :] == tuple(range(11, 81))
    assert m.identity == 100.0
    assert m.aligned == 70


def test_a_grafted_loop_keeps_both_flanks_mapped():
    # 4 residues grafted into the middle of a 22-residue peptide (an RGDF loop,
    # as in the MccJ25 variants): only the ends are trimmed, never a flank
    wt = "GGAGHVPEYFVGIGTPISFYGG"
    chain = wt[:8] + "RGDF" + wt[12:]
    m = um.align(chain, "MKT" + wt + "LLKEEA")
    assert m.positions == tuple(range(4, 26))
    assert m.identity == pytest.approx(100 * 18 / 22)
    assert um.consistent(m)


def test_an_unknown_residue_neither_matches_nor_breaks_the_alignment():
    # sulfotyrosines deposited as X in a 16-residue peptide
    peptide = ASYN[120:136]
    chain = peptide[:3] + "X" + peptide[4:9] + "X" + peptide[10:]
    m = um.align(chain, ASYN)
    assert m.positions == tuple(range(121, 137))
    assert m.identity == 100.0


def test_an_unrelated_sequence_is_not_consistent():
    assert not um.consistent(um.align(CAM, ASYN))


def test_non_standard_residues_align():
    chain = ASYN[:20] + "U" + ASYN[21:60]
    m = um.align(chain, ASYN)
    assert m.positions[:20] == tuple(range(1, 21))
    assert m.positions[21:] == tuple(range(22, 61))
    assert m.identity < 100  # selenocysteine is not the UniProt residue


def test_an_empty_chain_maps_to_nothing():
    m = um.align("", ASYN)
    assert m.positions == () and m.aligned == 0 and not um.consistent(m)


def test_a_short_peptide_needs_half_of_it_aligned():
    assert um.consistent(um.align(ASYN[100:112], ASYN))
    assert not um.consistent(um.align("GSHMGSGSGSHH" + ASYN[100:105], ASYN))


def test_a_fusion_partner_keeps_its_link_by_aligned_length():
    # 35 residues of the linked protein inside a 114-residue fusion construct
    m = um.align(CAM + ASYN[40:75], ASYN)
    assert m.coverage < um.MIN_COVERAGE and m.aligned >= um.MIN_ALIGNED
    assert um.consistent(m)


# --------------------------------------------------------------------------- #
# choosing the chain's accessions
# --------------------------------------------------------------------------- #


@pytest.fixture
def seqs():
    return seqs_of(
        us.Entry("P37840", "reviewed", (), 9606, 1, ASYN),
        us.Entry("P0DP23", "reviewed", (), 9606, 1, CAM),
        us.Entry("A0A0A0ASY1", "unreviewed", (), 9598, 1, ASYN),
        us.Entry("Q9ASYN", "reviewed", (), 10090, 1, mutate(ASYN, 87, "N")),
        us.Entry("P0ASYH", "reviewed", (), 10116, 1, ASYN[:70]),
        us.Entry("P99OLD", "merged", ("P37840",), None, None, ""),
        us.Entry("P99DEL", "deleted", (), None, None, ""),
    )


def test_an_engineered_variant_keeps_its_deposited_link(seqs):
    # 4 substitutions in a 25-residue peptide: 84 % identical, still the protein
    chain = ASYN[60:85]
    for pos in (6, 11, 16, 20):  # inside, so the end trimming keeps every residue
        chain = mutate(chain, pos, "W")
    choice = um.choose(chain, [("sifts", ["P37840"])], seqs)
    assert choice.accessions == ["P37840"]
    assert choice.mapping.identity == pytest.approx(84.0)


def test_a_link_to_another_protein_is_dropped_and_the_next_tier_used(seqs):
    choice = um.choose(ASYN, [("author", ["P0DP23"]), ("sifts", ["P37840"])], seqs)
    assert choice.accessions == ["P37840"]
    assert choice.source == "sifts"
    assert choice.mapping.positions == tuple(range(1, 141))


def test_every_consistent_accession_of_the_tier_is_kept_best_first(seqs):
    choice = um.choose(ASYN, [("author", ["P0ASYH", "P0DP23", "P37840"])], seqs)
    assert choice.accessions == ["P37840", "P0ASYH"]
    assert choice.mapping.accession == "P37840"


def test_a_merged_accession_is_kept_as_its_successor(seqs):
    choice = um.choose(ASYN, [("author", ["P99OLD"])], seqs)
    assert choice.accessions == ["P37840"]


def test_deleted_and_unknown_accessions_are_dropped(seqs):
    choice = um.choose(ASYN, [("author", ["P99DEL", "O00000"])], seqs)
    assert choice == um.Choice([], None, None)


def test_the_search_fills_a_chain_without_a_kept_link(seqs):
    choice = um.choose(ASYN, [("author", ["P0DP23"])], seqs, search_hits=["P37840"])
    assert choice.accessions == ["P37840"] and choice.source == um.SEARCH_SOURCE


def test_a_search_hit_needs_the_stricter_identity(seqs):
    chain = ASYN[:60]
    for pos in (5, 15, 25, 35, 45):  # 55/60 = 91.7 % identical
        chain = mutate(chain, pos, "W")
    assert um.consistent(um.align(chain, ASYN))
    assert um.choose(chain, [], seqs, search_hits=["P37840"]).accessions == []


def test_search_hits_tied_at_the_best_match_are_all_kept_reviewed_first(seqs):
    choice = um.choose(ASYN, [], seqs, search_hits=["A0A0A0ASY1", "Q9ASYN", "P37840"])
    # the mouse sequence differs at one residue: not tied
    assert choice.accessions == ["P37840", "A0A0A0ASY1"]


def test_search_ties_are_capped(seqs, monkeypatch):
    monkeypatch.setattr(um, "MAX_SEARCH_IDS", 1)
    choice = um.choose(ASYN, [], seqs, search_hits=["A0A0A0ASY1", "P37840"])
    assert choice.accessions == ["P37840"]


def test_no_link_and_no_hit_gives_nothing(seqs):
    assert um.choose(ASYN, [], seqs) == um.Choice([], None, None)


def test_the_chosen_source_names_where_the_kept_accessions_come_from(seqs):
    """Tier 1 lists the best SIFTS accession beside an author accession SIFTS
    does not name; when only the SIFTS one matches, the chain's source is sifts."""
    links = [
        uniprot_link("P0DP23"),  # a partner's accession on the entity
        uniprot_link("P37840", "sifts", "sifts", 100.0, 100.0),
    ]
    entry = xr.EntryXrefs(entity={"1": links}, polypeptide_entities={"1"})
    assert entry.uniprot_tiers(links)[0] == ("author", ["P0DP23", "P37840"])
    assert um.choose(ASYN, entry.uniprot_tiers(links), seqs).source == "author"
    choice = um.choose_chain(ASYN, entry, links, seqs)
    assert (choice.accessions, choice.source) == (["P37840"], "sifts")
    # a search hit keeps its own source
    choice = um.choose_chain(CAM, entry, [], seqs, search_hits=["P0DP23"])
    assert (choice.accessions, choice.source) == (["P0DP23"], um.SEARCH_SOURCE)
