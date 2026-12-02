"""The sequence search behind the ``sequence`` level of ``uniprot_ids``: MMseqs2
against the dated UniProt file, returning candidates for
``trizod.bmrb.uniprot_map.choose`` to align and accept. Skips without mmseqs."""

import shutil

import pytest

from trizod.bmrb import uniprot_source as us
from trizod.dataset import uniprot_search as usr

from ._uniprot_fixtures import ASYN, CAM, LYSO, seqs_of

requires_mmseqs = pytest.mark.skipif(
    shutil.which("mmseqs") is None, reason="mmseqs binary not found in PATH"
)


@pytest.fixture
def seqs():
    return seqs_of(
        us.Entry("P37840", "reviewed", (), 9606, 1, ASYN),
        us.Entry("P0DP23", "reviewed", (), 9606, 1, CAM),
        us.Entry("P99OLD", "merged", ("P37840",), None, None, ""),
    )


@requires_mmseqs
def test_the_search_finds_the_protein_a_construct_comes_from(seqs, tmp_path):
    construct = "GSHM" + ASYN[20:120]
    hits = usr.search([construct, LYSO], seqs, tmp_path, threads=1)
    assert hits[construct][0] == "P37840"
    assert "P0DP23" not in hits[construct]
    assert hits.get(LYSO, []) == []


@requires_mmseqs
def test_each_distinct_sequence_is_searched_once(seqs, tmp_path):
    hits = usr.search([ASYN, ASYN, CAM], seqs, tmp_path, threads=1)
    assert set(hits) == {ASYN, CAM}
    assert hits[CAM][0] == "P0DP23"


def test_no_query_runs_no_search(seqs, tmp_path):
    assert usr.search([], seqs, tmp_path) == {}


@requires_mmseqs
def test_a_construct_with_a_deleted_loop_is_still_proposed(tmp_path):
    # MMseqs2 counts the 70 gap columns against identity; the re-alignment
    # does not, so the pre-filter must not drop the hit
    protein = CAM + LYSO
    construct = protein[:60] + protein[130:]
    seqs = seqs_of(us.Entry("P0FAKE", "reviewed", (), 9606, 1, protein))
    hits = usr.search([construct], seqs, tmp_path, threads=1)
    assert hits.get(construct) == ["P0FAKE"]


@requires_mmseqs
def test_hits_tied_at_the_best_score_are_all_kept_reviewed_first(tmp_path):
    # one sequence in 31 entries: the reviewed one sorts last by accession
    entries = [
        us.Entry(f"A0{i:04d}", "unreviewed", (), 9598, 1, ASYN)
        for i in range(usr.MAX_CANDIDATES + 5)
    ]
    seqs = seqs_of(*entries, us.Entry("P37840", "reviewed", (), 9606, 1, ASYN))
    hits = usr.search([ASYN], seqs, tmp_path, threads=1)
    assert hits[ASYN][0] == "P37840"
    assert len(hits[ASYN]) == len(entries) + 1


def test_the_search_never_reads_a_peptide_as_nucleotides():
    # a GAGA... peptide of A/C/G/T letters would be auto-detected as DNA
    opts = usr.SEARCH_OPTIONS
    assert opts[opts.index("--dbtype") + 1] == "1"
