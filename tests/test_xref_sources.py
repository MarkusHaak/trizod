"""Dated external sources for the cross-references: BMRB's BMRB<->PDB match list,
SIFTS (PDB chain -> UniProt) and the wwPDB SEQRES sequences.

The NMR-STAR snapshot does not carry every same-deposition PDB entry, and never
the UniProt accession of the PDB chain. These three public flat files fill both,
per chain: a PDB chain is used only if its sequence matches the TriZOD chain,
so the partner of a complex never lends its UniProt accession. Every file is
pinned by a SHA-256 manifest, so a build names exactly what it read.
"""

import gzip
import hashlib
import json

import pytest

from trizod.bmrb import xref_sources as xs
from trizod.bmrb import xrefs as xr

UBQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
PARTNER = "GSHMDEEELLRKAIELSLKESRNSA"  # a different protein in the same structure


def _gz(path, text):
    with gzip.open(path, "wt") as fh:
        fh.write(text)


@pytest.fixture
def sources(tmp_path):
    d = tmp_path / "xref_sources"
    d.mkdir()
    (d / xs.BMRB_PDB_MATCH).write_text(
        "16000,1D3Z\n"  # > 15000: same ADIT-NMR session
        "16000,2ABC\n"
        "4020,1brv\n"  # older: author- or annotator-supplied
        "17000,9ZZZ\n"  # a structure with no SEQRES/SIFTS rows
    )
    _gz(
        d / xs.SEQRES,
        f">1d3z_A mol:protein length:76  UBIQUITIN\n{UBQ}\n"
        f">1d3z_B mol:protein length:25  PARTNER\n{PARTNER}\n"
        ">1d3z_C mol:na length:10  DNA\nACGTACGTAC\n"
        f">2abc_A mol:protein length:80  UBIQUITIN, TAGGED\nGSHM{UBQ}\n"
        f">5xyz_A mol:protein length:76  UBIQUITIN\n{UBQ}\n"
        f">1brv_A mol:protein length:76  UBIQUITIN\n{UBQ}\n"
        f">6fus_A mol:protein length:105  UBIQUITIN-PARTNER FUSION\n"
        f"{UBQ}GSGS{PARTNER}\n",
    )
    _gz(
        d / xs.SIFTS,
        "# 2026/11/08 - 12:37 | PDB: 45.26 | UniProt: 2026.04\n"
        "PDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\tPDB_BEG\tPDB_END\tSP_BEG\tSP_END\n"
        "1d3z\tA\tP0CG48\t1\t76\t1\t76\t609\t684\n"
        "1d3z\tB\tQ99999\t1\t25\t1\t25\t1\t25\n"
        "2abc\tA\tP0CG48\t5\t80\t1\t76\t609\t684\n"
        "5xyz\tA\tP62988\t1\t76\t1\t76\t1\t76\n"
        "1brv\tA\tP0CG47\t1\t76\t1\t76\t1\t76\n"
        "6fus\tA\tP0CG48\t1\t76\t1\t76\t609\t684\n"
        "6fus\tA\tQ99999\t81\t105\t81\t105\t1\t25\n",
    )
    files = {}
    for name in (xs.BMRB_PDB_MATCH, xs.SEQRES, xs.SIFTS):
        data = (d / name).read_bytes()
        files[name] = {
            "url": f"https://example.org/{name}",
            "retrieved": "2026-11-13T12:00:00Z",
            "last_modified": "Wed, 11 Nov 2026 20:05:04 GMT",
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        }
    (d / xs.MANIFEST).write_text(json.dumps({"files": files}))
    return d


def _author_pdb(pdb_id):
    return xr.Xref(
        xr.PDB, pdb_id, "author", None, None, "Related_entries", "PDB", pdb_id
    )


def _snapshot_exact(pdb_id):
    return xr.Xref(
        xr.PDB, pdb_id, "exact", None, None, "Related_entries", "PDB", pdb_id
    )


# --------------------------------------------------------------------------- #
# sequence matching
# --------------------------------------------------------------------------- #


def test_identical_sequences_match_fully():
    assert xs.sequence_match(UBQ, UBQ) == (100.0, 100.0)


def test_a_tag_on_the_structure_does_not_lower_the_match():
    assert xs.sequence_match(UBQ, "GSHM" + UBQ) == (100.0, 100.0)


def test_a_point_mutation_lowers_identity_not_coverage_much():
    mutant = UBQ[:30] + ("A" if UBQ[30] != "A" else "G") + UBQ[31:]
    coverage, identity = xs.sequence_match(UBQ, mutant)
    assert 98 < coverage < 100 and 98 < identity < 100


def test_a_chance_match_outside_the_alignment_does_not_count():
    # a tag letter far upstream (G) matched across a long gap would stretch the
    # span: the local alignment pays for the gap, so only ubiquitin is matched
    coverage, identity = xs.sequence_match("GSHM" + UBQ, "G" + PARTNER * 2 + UBQ)
    assert identity == 100.0
    assert coverage == pytest.approx(100 * 76 / 80, abs=0.01)


def test_a_substitution_near_an_end_keeps_the_residues_beyond_it():
    # insulin B chain variants: the ends are not trimmed, G and I still match
    coverage, identity = xs.sequence_match(
        "GITEQCCTSICSLYQLENYCN", "GIVEQCCTSICSLYQLENYCN"
    )
    assert coverage == identity == pytest.approx(100 * 20 / 21, abs=0.01)
    assert coverage >= xs.MIN_COVERAGE and identity >= xs.MIN_IDENTITY


def test_an_unrelated_sequence_does_not_match():
    coverage, _identity = xs.sequence_match(UBQ, PARTNER)
    assert coverage < xs.MIN_COVERAGE


def test_empty_sequences_do_not_match():
    assert xs.sequence_match("", UBQ) == (0.0, 0.0)


@pytest.mark.parametrize(
    ("query", "subject"),
    [
        ("XVPML", "YVPML"),  # 1H9O chain B: phosphotyrosine, X in the BMRB chain
        ("YVPMX", "YVPML"),
        (UBQ[:20] + "X" + UBQ[21:], UBQ),
        (UBQ[:20] + "XX" + UBQ[22:], "GSHM" + UBQ),
        ("RVRTRKGRRIRIXP", "RVRTRKGRRIRIPP"),  # 30046: X before the same letter
        ("XSKTFIQVXX", "XSKTFIQVPX"),  # 31240: an X on an X counts as before
    ],
)
def test_a_modified_residue_matches_its_parent_letter(query, subject):
    """A modified residue is X in the BMRB chain and its parent letter in the
    wwPDB SEQRES file: an X the alignment places on a residue counts as a
    match (source-check X1)."""
    assert xs.sequence_match(query, subject) == (100.0, 100.0)


def test_an_x_does_not_hide_a_substitution():
    # the X counts, the K/R substitution beside it does not
    coverage, identity = xs.sequence_match("MAXKLV", "MAYRLV")
    assert coverage == pytest.approx(100 * 5 / 6, abs=0.01)
    assert identity == pytest.approx(100 * 5 / 6, abs=0.01)


def test_a_chain_of_mostly_x_does_not_match_on_its_x():
    # X counts only beside at least as many real matches: a placeholder chain
    # (I-08) cannot reach the thresholds on a few real residues
    coverage, _ = xs.sequence_match("XXXXXAXXXX", "MKLVNAGTRE")
    assert coverage == 10.0
    assert xs.sequence_match("XXVPML", "YYVPML") == (100.0, 100.0)


# --------------------------------------------------------------------------- #
# reading the files
# --------------------------------------------------------------------------- #


def test_bmrb_pdb_match_is_read_upper_case(sources):
    got = xs.read_bmrb_pdb_match(sources / xs.BMRB_PDB_MATCH)
    assert got["16000"] == {"1D3Z", "2ABC"}
    assert got["4020"] == {"1BRV"}


def test_seqres_keeps_protein_chains_of_the_wanted_structures_only(sources):
    got = xs.read_seqres(sources / xs.SEQRES, {"1D3Z"})
    assert set(got) == {"1D3Z"}
    assert got["1D3Z"] == {"A": UBQ, "B": PARTNER}


def test_sifts_is_read_per_chain_for_the_wanted_structures_only(sources):
    got = xs.read_sifts(sources / xs.SIFTS, {"1D3Z", "2ABC"})
    assert got == {
        "1D3Z": {
            "A": [xs.SiftsSegment("P0CG48", 1, 76)],
            "B": [xs.SiftsSegment("Q99999", 1, 25)],
        },
        "2ABC": {"A": [xs.SiftsSegment("P0CG48", 5, 80)]},
    }


def test_load_refuses_a_file_that_does_not_match_its_manifest(sources):
    (sources / xs.BMRB_PDB_MATCH).write_text("16000,1D3Z\n")
    with pytest.raises(ValueError, match="sha256"):
        xs.ExternalSources.load(sources, ["16000"])


def test_load_refuses_a_directory_without_a_manifest(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"MANIFEST\.json"):
        xs.ExternalSources.load(tmp_path, ["16000"])


# --------------------------------------------------------------------------- #
# per-chain links
# --------------------------------------------------------------------------- #


@pytest.fixture
def ext(sources):
    # 5XYZ: an exact PDB entry named only by an entry's NMR-STAR snapshot
    return xs.ExternalSources.load(
        sources, ["16000", "4020", "17000"], extra_pdb_ids=["5XYZ", "6FUS"]
    )


def _keys(links):
    return {(x.db, x.accession, x.source, x.origin) for x in links}


def test_matched_pdb_entries_are_exact_after_15000_and_unspecified_before(ext):
    new = _keys(ext.links("16000", UBQ, []))
    assert (xr.PDB, "1D3Z", "exact", xs.ORIGIN_MATCH) in new
    assert (xr.PDB, "2ABC", "exact", xs.ORIGIN_MATCH) in new
    old = _keys(ext.links("4020", UBQ, []))
    assert (xr.PDB, "1BRV", "unspecified", xs.ORIGIN_MATCH) in old


def test_uniprot_comes_from_the_sequence_matched_chain_only(ext):
    links = ext.links("16000", UBQ, [])
    uni = [x for x in links if x.db == xr.UNIPROT]
    # 1D3Z chain A and 2ABC chain A match; the partner chain B (Q99999) does not
    assert {x.accession for x in uni} == {"P0CG48"}
    assert all(x.source == "sifts" and x.origin == xs.ORIGIN_SIFTS for x in uni)
    best = uni[0]
    assert (best.coverage, best.identity) == (100.0, 100.0)
    assert best.details.startswith("1D3Z chain A")


def test_the_partner_chain_gets_the_partner_accession(ext):
    uni = [x for x in ext.links("16000", PARTNER, []) if x.db == xr.UNIPROT]
    assert [x.accession for x in uni] == ["Q99999"]


def test_a_fusion_partner_accession_is_not_given_to_one_half(ext):
    # 16873_1_1_1 (GB1) matched inside GB1 fusions such as 2I2Y and was given
    # the partner's accessions: only the segment its residues align to counts
    author = _author_pdb("6FUS")
    for chain, accession in ((UBQ, "P0CG48"), (PARTNER, "Q99999")):
        uni = [x for x in ext.links("18000", chain, [author]) if x.db == xr.UNIPROT]
        assert [x.accession for x in uni] == [accession]


def test_a_chimera_chain_gets_the_accession_of_each_part(ext):
    uni = [
        x.accession
        for x in ext.links("18000", f"{UBQ}GSGS{PARTNER}", [_author_pdb("6FUS")])
        if x.db == xr.UNIPROT
    ]
    assert uni == ["P0CG48", "Q99999"]


@pytest.mark.parametrize(
    ("segments", "aligned", "expected"),
    [
        # most of the aligned residues, or most of the segment
        ([xs.SiftsSegment("A", 1, 100)], range(1, 51), ["A"]),
        ([xs.SiftsSegment("A", 1, 10)], range(1, 101), ["A"]),
        # a few residues of a long partner segment
        ([xs.SiftsSegment("B", 98, 300)], range(1, 101), []),
        # one accession in two segments (102L chain A)
        (
            [xs.SiftsSegment("A", 1, 40), xs.SiftsSegment("A", 42, 165)],
            range(1, 166),
            ["A"],
        ),
    ],
)
def test_segment_accessions(segments, aligned, expected):
    assert xs.segment_accessions(segments, set(aligned)) == expected


def test_snapshot_exact_pdb_entries_are_used_for_sifts_too(ext):
    # entry 18000 is not in the BMRB match file; its snapshot names 5XYZ
    links = ext.links("18000", UBQ, [_snapshot_exact("5XYZ")])
    assert [x.accession for x in links if x.db == xr.UNIPROT] == ["P62988"]
    # the snapshot's own link is not repeated by the external source
    assert not [x for x in links if x.db == xr.PDB]


def test_blast_pdb_hits_are_not_used_for_sifts(ext):
    blast = xr.Xref(
        xr.PDB, "5XYZ", "blast", 100.0, 100.0, "Entity_db_link", "PDB", "5XYZ"
    )
    assert ext.links("18000", UBQ, [blast]) == []


def test_author_pdb_links_are_used_for_sifts_too(ext):
    """A depositor-named structure (e.g. a "Crystal structure" related entry)
    lends its accession under the same sequence check as the entry's own."""
    author = xr.Xref(
        xr.PDB, "5XYZ", "author", None, None, "Related_entries", "PDB", "5XYZ"
    )
    links = ext.links("18000", UBQ, [author])
    assert [(x.accession, x.source) for x in links] == [("P62988", "sifts")]
    # ... and only when the sequence matches
    assert ext.links("18000", PARTNER, [author]) == []


def test_unspecified_pdb_links_from_the_snapshot_are_not_used(ext):
    legacy = xr.Xref(
        xr.PDB, "5XYZ", "unspecified", None, None, "Entity_db_link", "PDB", "5XYZ"
    )
    assert ext.links("18000", UBQ, [legacy]) == []


def test_a_structure_without_sequence_or_sifts_rows_adds_only_the_pdb_link(ext):
    links = ext.links("17000", UBQ, [])
    assert _keys(links) == {(xr.PDB, "9ZZZ", "exact", xs.ORIGIN_MATCH)}


def test_a_chain_with_a_modified_residue_gets_the_sifts_accession(ext):
    phospho = UBQ[:64] + "X" + UBQ[65:]  # pS65 ubiquitin
    uni = [x for x in ext.links("16000", phospho, []) if x.db == xr.UNIPROT]
    assert {x.accession for x in uni} == {"P0CG48"}
    assert (uni[0].coverage, uni[0].identity) == (100.0, 100.0)


def _tracking(pdb_id, source):
    return xr.Xref(
        xr.PDB,
        pdb_id,
        source,
        None,
        None,
        "Related_entries",
        "PDB",
        pdb_id,
        "BMRB Entry Tracking System",
    )


def test_an_older_tracking_link_is_searched_and_not_repeated(ext):
    """A BMRB Entry Tracking System row of an entry <= 15000 is 'unspecified'
    but still the entry's own structure: SIFTS is read for it, and the match
    file does not add it a second time."""
    links = ext.links("4020", UBQ, [_tracking("1BRV", "unspecified")])
    assert not [x for x in links if x.db == xr.PDB]
    assert [x.accession for x in links if x.db == xr.UNIPROT] == ["P0CG47"]
    # also when the match file does not list the entry
    links = ext.links("4021", UBQ, [_tracking("1BRV", "unspecified")])
    assert [x.accession for x in links if x.db == xr.UNIPROT] == ["P0CG47"]


def test_load_for_reads_the_structures_the_snapshot_links_name(sources):
    """The snapshot's own (exact, author, tracking) PDB entries are read too:
    5XYZ is in no match-file row."""
    entry = xr.EntryXrefs(entity={"1": [_snapshot_exact("5XYZ")]})
    ext = xs.ExternalSources.load_for(sources, {"18000": entry}, ["18000"])
    assert set(ext.seqres) == {"5XYZ"} and set(ext.sifts) == {"5XYZ"}
    blast = xr.Xref(
        xr.PDB, "5XYZ", "blast", 100.0, 100.0, "Entity_db_link", "PDB", "5XYZ"
    )
    entry = xr.EntryXrefs(entity={"1": [blast]})
    assert (
        xs.ExternalSources.load_for(sources, {"18000": entry}, ["18000"]).seqres == {}
    )


def test_chain_links_add_the_external_links_to_the_snapshots(ext):
    entry = xr.EntryXrefs(entity={"1": [_snapshot_exact("5XYZ")]})
    own = entry.for_entity("1")
    assert xs.chain_links(entry, "1", "18000", UBQ) == own
    links = xs.chain_links(entry, "1", "18000", UBQ, ext)
    assert links == xr.rank_links(own + ext.links("18000", UBQ, own))
    assert [x.accession for x in links if x.db == xr.UNIPROT] == ["P62988"]


def test_each_sequence_pair_is_aligned_once(ext, monkeypatch):
    calls, align = [], xs._alignment

    def counted(query, subject):
        calls.append((query, subject))
        return align(query, subject)

    monkeypatch.setattr(xs, "_alignment", counted)
    first = ext.links("16000", UBQ, [])
    assert ext.links("16000", UBQ, []) == first  # a second chain of one sequence
    assert len(calls) == len(set(calls)) == 3  # 1D3Z A and B, 2ABC A


def test_manifest_summary_names_every_file(ext):
    summary = ext.provenance()
    assert set(summary["files"]) == {xs.BMRB_PDB_MATCH, xs.SEQRES, xs.SIFTS}
    assert all("sha256" in f and "url" in f for f in summary["files"].values())
    assert summary["min_coverage"] == xs.MIN_COVERAGE


# --------------------------------------------------------------------------- #
# ranking with the snapshot links
# --------------------------------------------------------------------------- #


def test_sifts_ranks_after_author_and_before_blast():
    assert xr.SOURCES.index("author") < xr.SOURCES.index("sifts")
    assert xr.SOURCES.index("sifts") < xr.SOURCES.index("unspecified")


def test_uniprot_ids_prefer_author_then_sifts_then_full_blast_hits(ext):
    blast = xr.Xref(
        xr.UNIPROT, "P0CG47", "blast", 100.0, 100.0, "Entity_db_link", "SP", "P0CG47"
    )
    author = xr.Xref(
        xr.UNIPROT, "P0CG48", "author", None, None, "Entity_db_link", "UNP", "P0CG48"
    )
    sifts = ext.links("16000", UBQ, [])
    assert xr.uniprot_ids(xr.rank_links([blast, *sifts])) == (["P0CG48"], "sifts")
    assert xr.uniprot_ids(xr.rank_links([blast, author, *sifts])) == (
        ["P0CG48"],
        "author",
    )
    assert xr.uniprot_ids(xr.rank_links([blast])) == (["P0CG47"], "blast")


# --------------------------------------------------------------------------- #
# downloading
# --------------------------------------------------------------------------- #


class _Response:
    """A urlopen response that announces ``announced`` bytes and sends ``body``."""

    def __init__(self, body, announced):
        self._body = body
        self.headers = {"Content-Length": str(announced), "Last-Modified": "x"}

    def read(self, n=-1):
        out, self._body = (
            (self._body, b"") if n < 0 else (self._body[:n], self._body[n:])
        )
        return out

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fetch(monkeypatch, tmp_path, body, announced):
    import urllib.request

    monkeypatch.setattr(xs, "URLS", {xs.BMRB_PDB_MATCH: "https://example.org/x"})
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *a, **k: _Response(body, announced)
    )
    return xs.fetch(tmp_path / "out", "2026-12-02T00:00:00Z")


def test_fetch_records_a_complete_download(monkeypatch, tmp_path):
    manifest = _fetch(monkeypatch, tmp_path, b"16000,1D3Z\n", 11)
    assert manifest["files"][xs.BMRB_PDB_MATCH]["bytes"] == 11


def test_fetch_refuses_a_truncated_download(monkeypatch, tmp_path):
    # urllib returns a short body without error when the server closes early
    with pytest.raises(OSError, match="truncated"):
        _fetch(monkeypatch, tmp_path, b"16000,1D3Z\n", 1000)
    assert not (tmp_path / "out" / xs.BMRB_PDB_MATCH).exists()
    assert not (tmp_path / "out" / xs.MANIFEST).exists()
