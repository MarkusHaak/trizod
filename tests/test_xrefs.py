"""UniProt / PDB cross-references per chain, read from the NMR-STAR snapshot.

The BMRB records three kinds of external link, with very different reliability:

* ``_Related_entries`` rows whose relationship is the *BMRB Entry Tracking
  System*: the PDB entry deposited together with this BMRB entry (``exact``
  for BMRB IDs above 15000, ``unspecified`` before);
* ``_Entity_db_link`` / ``_Assembly_db_link`` rows with ``Author_supplied=yes``
  and author-typed ``_Related_entries`` rows (``author``);
* ``_Entity_db_link`` rows with ``Author_supplied=no``: BMRB annotator BLAST
  hits, which include homologs (``blast``), carrying ``Seq_identity`` and the
  query coverage ``Seq_query_to_submitted_percent``.

These tests pin that the three stay apart, that accessions are normalised only
when they really are accessions, and which accessions reach ``uniprot_ids``.
"""

import pynmrstar
import pytest

from trizod.bmrb import xrefs as xr

from ._uniprot_fixtures import uniprot_link

ENTRY = """\
data_99999

save_entry_information
   _Entry.Sf_category    entry_information
   _Entry.Sf_framecode   entry_information
   _Entry.ID             99999

   loop_
      _Related_entries.Database_name
      _Related_entries.Database_accession_code
      _Related_entries.Relationship
      _Related_entries.Entry_ID

      PDB   1abc   'BMRB Entry Tracking System'   99999
      PDB   2XYZ   'Crystal structure'            99999
      BMRB  12345  .                              99999
      PDB   .      .                              99999
   stop_
save_

save_assembly
   _Assembly.Sf_category    assembly
   _Assembly.Sf_framecode   assembly
   _Assembly.ID             1

   loop_
      _Assembly_db_link.Author_supplied
      _Assembly_db_link.Database_code
      _Assembly_db_link.Accession_code
      _Assembly_db_link.Entry_details
      _Assembly_db_link.Assembly_ID

      yes   PDB   3DEF_A   'complex with partner'   1
      .     PDB   1ABC     .                        1
   stop_
save_

save_entity_1
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_1
   _Entity.ID             1

   loop_
      _Entity_db_link.Ordinal
      _Entity_db_link.Author_supplied
      _Entity_db_link.Database_code
      _Entity_db_link.Accession_code
      _Entity_db_link.Seq_query_to_submitted_percent
      _Entity_db_link.Seq_identity
      _Entity_db_link.Entity_ID

      1   no    SP    Q00001        100.00   98.00    1
      2   no    SP    P01308        100.00   100.00   1
      3   yes   UNP   p04156-2      .        .        1
      4   no    PDB   4ABC          100.00   100.00   1
      5   no    GB    AAA12345      100.00   100.00   1
      6   yes   UNP   B2MG_HUMAN    .        .        1
      7   no    SP    P01308        100.00   100.00   1
   stop_
save_

save_entity_2
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_2
   _Entity.ID             2

   loop_
      _Entity_db_link.Ordinal
      _Entity_db_link.Author_supplied
      _Entity_db_link.Database_code
      _Entity_db_link.Accession_code
      _Entity_db_link.Seq_query_to_submitted_percent
      _Entity_db_link.Seq_identity
      _Entity_db_link.Entity_ID

      1   no   SP           P69905   95.00    100.00   2
      2   .    SWISS-PROT   P69906   100      100      2
      3   no   SP           P69907   100.00   100.00   2
   stop_
save_

save_entity_3
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_3
   _Entity.ID             3
save_
"""


@pytest.fixture(scope="module")
def parsed():
    return xr.parse_xrefs(pynmrstar.Entry.from_string(ENTRY))


def _key(x):
    return (x.db, x.accession, x.source, x.origin)


# --------------------------------------------------------------------------- #
# normalisation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("code", "db"),
    [
        ("UNP", xr.UNIPROT),
        ("UniProt", xr.UNIPROT),
        ("UniProtKB", xr.UNIPROT),
        ("SP", xr.UNIPROT),
        ("SWS", xr.UNIPROT),
        ("SWISS-PROT", xr.UNIPROT),
        ("swissprot", xr.UNIPROT),
        ("Swiss_Prot", xr.UNIPROT),
        ("TrEMBL", xr.UNIPROT),
        ("UniProtKB/Swiss-Prot", xr.UNIPROT),
        ("UNIPROT KB/SWISS PROT", xr.UNIPROT),
        ("PDB", xr.PDB),
        ("pdb", xr.PDB),
        ("RCSB PDB", xr.PDB),
        ("GB", None),
        ("REF", None),
        ("BMRB", None),
        ("PDB_DEV", None),  # integrative structures, not the PDB archive
        (".", None),
        ("", None),
        (None, None),
    ],
)
def test_database_codes_map_to_uniprot_or_pdb_only(code, db):
    assert xr.normalize_db(code) == db


@pytest.mark.parametrize(
    ("raw", "acc"),
    [
        ("P04156", "P04156"),
        ("p04156", "P04156"),
        (" Q8BGM4-1 ", "Q8BGM4"),  # isoform -> base accession
        ("A0A024R161", "A0A024R161"),  # 10-character accession
        ("P01308.2", "P01308"),  # sequence version
        ("B2MG_HUMAN", None),  # an entry NAME, not an accession
        ("NP_000043.3", None),  # RefSeq typed into a UniProt field
        ("301555", None),
        ("Q05086H", None),  # a typo is no accession
        (".", None),
        ("", None),
        (None, None),
    ],
)
def test_uniprot_accessions_are_validated(raw, acc):
    assert xr.normalize_uniprot(raw) == acc


@pytest.mark.parametrize(
    ("raw", "acc"),
    [
        ("Q9U556_BOMMO", "Q9U556"),  # a TrEMBL entry name holds the accession
        ("P9WKD3[43 - 307]", "P9WKD3"),  # a residue range after it
        ("Q64512|1491-1579", "Q64512"),
        ("C5H617 (C5H617_9ROSI)", "C5H617"),  # the same accession twice
        ("DDX4_HUMAN (Q9NQ10)", "Q9NQ10"),
        ("UniProtKB accession: P37840", "P37840"),
        ("P03313 * POLG_CXB3N", "P03313"),
        ("Q7A1E8-STAAW", "Q7A1E8"),
        ("P12345 / Q67890", None),  # two accessions: not one chain's
    ],
)
def test_an_accession_inside_a_longer_string_is_found(raw, acc):
    # 160 deposited UniProt values of the 2026-11-11 snapshot are no bare
    # accession; the one accession-shaped word of the value is used
    assert xr.normalize_uniprot(raw) == acc


@pytest.mark.parametrize(
    ("raw", "acc"),
    [
        ("1abc", "1ABC"),
        ("2FIF_E", "2FIF"),  # chain suffix dropped
        ("2fif:E", "2FIF"),
        ("pdb_00001abc", "1ABC"),  # extended PDB ID
        ("CKK1", None),
        ("rcsb101202", None),
        ("19291", None),  # a BMRB ID in a PDB field
        (".", None),
        (None, None),
    ],
)
def test_pdb_ids_are_validated(raw, acc):
    assert xr.normalize_pdb(raw) == acc


# --------------------------------------------------------------------------- #
# parsing + provenance
# --------------------------------------------------------------------------- #


def test_tracking_system_pdb_is_exact_and_other_related_entries_are_author(parsed):
    entry = {_key(x) for x in parsed.entry}
    assert (xr.PDB, "1ABC", "exact", "Related_entries") in entry
    assert (xr.PDB, "2XYZ", "author", "Related_entries") in entry
    # BMRB-to-BMRB links and empty accessions are not cross-references
    assert all(x.db in (xr.UNIPROT, xr.PDB) for x in parsed.entry)
    assert all(x.raw_accession not in ("", ".") for x in parsed.entry)


def test_tracking_system_pdb_of_an_older_entry_is_unspecified():
    """BMRB's README: only for BMRB IDs above 15000 did the BMRB and PDB
    depositions come from one ADIT-NMR session. Before that the link was
    supplied by the author or an annotator, which is 'unspecified' here, as
    for the BMRB match file (``xref_sources``)."""
    old = xr.parse_xrefs(pynmrstar.Entry.from_string(ENTRY.replace("99999", "4999")))
    (track,) = [
        x for x in old.entry if x.accession == "1ABC" and x.origin == "Related_entries"
    ]
    assert track.source == "unspecified"
    assert xr.is_tracking_link(track)
    # it is still the entry's own structure: pdb_ids keep it, first
    assert xr.confident_pdb_ids(old.for_entity("1")) == ["1ABC", "2XYZ", "3DEF"]


@pytest.mark.parametrize(
    ("entry_id", "source"), [("15000", "unspecified"), ("15001", "exact")]
)
def test_the_adit_session_cut_is_above_15000(entry_id, source):
    parsed = xr.parse_xrefs(pynmrstar.Entry.from_string(ENTRY), entry_id=entry_id)
    (track,) = [
        x
        for x in parsed.entry
        if x.accession == "1ABC" and x.origin == "Related_entries"
    ]
    assert track.source == source


def test_only_tracking_system_rows_are_tracking_links(parsed):
    tracking = [x.accession for x in parsed.entry if xr.is_tracking_link(x)]
    assert tracking == ["1ABC"]


def test_assembly_links_keep_their_author_flag(parsed):
    entry = {_key(x) for x in parsed.entry}
    assert (xr.PDB, "3DEF", "author", "Assembly_db_link") in entry
    assert (xr.PDB, "1ABC", "unspecified", "Assembly_db_link") in entry
    (complex_,) = [x for x in parsed.entry if x.accession == "3DEF"]
    assert complex_.raw_accession == "3DEF_A"
    assert complex_.details == "complex with partner"


def test_entity_links_split_author_and_blast(parsed):
    links = parsed.entity["1"]
    by_acc = {(x.raw_accession, x.source) for x in links}
    assert ("p04156-2", "author") in by_acc
    assert ("P01308", "blast") in by_acc
    assert ("4ABC", "blast") in by_acc
    # GenBank is neither UniProt nor PDB
    assert all(x.raw_accession != "AAA12345" for x in links)


def test_blast_hits_carry_identity_and_coverage(parsed):
    (q,) = [x for x in parsed.entity["1"] if x.accession == "Q00001"]
    assert (q.identity, q.coverage) == (98.0, 100.0)
    (author,) = [x for x in parsed.entity["1"] if x.accession == "P04156"]
    assert (author.identity, author.coverage) == (None, None)


def test_entry_names_are_kept_but_have_no_accession(parsed):
    (name,) = [x for x in parsed.entity["1"] if x.raw_accession == "B2MG_HUMAN"]
    assert name.accession is None
    assert name.db == xr.UNIPROT and name.source == "author"


def test_missing_author_flag_is_unspecified_not_guessed(parsed):
    (x,) = [x for x in parsed.entity["2"] if x.accession == "P69906"]
    assert x.source == "unspecified"
    assert x.raw_db == "SWISS-PROT"


def test_entity_without_links_has_an_empty_list(parsed):
    assert parsed.entity["3"] == []


# --------------------------------------------------------------------------- #
# per chain: entity links + the entry's links, ranked and de-duplicated
# --------------------------------------------------------------------------- #


def test_chain_links_merge_entity_and_entry_links(parsed):
    chain = parsed.for_entity("1")
    keys = [_key(x) for x in chain]
    assert (xr.PDB, "1ABC", "exact", "Related_entries") in keys
    assert (xr.UNIPROT, "P04156", "author", "Entity_db_link") in keys
    # an entity the entry does not declare still gets the entry-level links
    assert {_key(x) for x in parsed.for_entity("42")} == {_key(x) for x in parsed.entry}


def test_chain_links_are_deduplicated(parsed):
    chain = parsed.for_entity("1")
    blast = [x for x in chain if x.accession == "P01308" and x.source == "blast"]
    assert len(blast) == 1


def test_chain_links_are_ordered_uniprot_first_then_by_confidence(parsed):
    chain = parsed.for_entity("1")
    dbs = [x.db for x in chain]
    assert dbs == sorted(dbs, key=[xr.UNIPROT, xr.PDB].index)
    pdb_sources = [x.source for x in chain if x.db == xr.PDB]
    rank = list(xr.SOURCES)
    assert pdb_sources == sorted(pdb_sources, key=rank.index)
    # within one source the deposited order (BMRB Ordinal) is kept
    blast = [x.accession for x in chain if x.db == xr.UNIPROT and x.source == "blast"]
    assert blast == ["Q00001", "P01308"]


# --------------------------------------------------------------------------- #
# convenience: uniprot_ids and the high-confidence PDB IDs
# --------------------------------------------------------------------------- #


def test_uniprot_ids_are_the_author_accessions_when_there_are_any(parsed):
    # entity 1 also has P01308 as a 100 %/100 % BLAST hit, and an author entry
    # NAME (B2MG_HUMAN, no accession): neither joins the author tier
    assert xr.uniprot_ids(parsed.for_entity("1")) == (["P04156"], "author")


def test_every_author_accession_is_listed_in_deposited_order():
    links = [
        xr.Xref(xr.UNIPROT, acc, "author", None, None, "Entity_db_link", "UNP", acc)
        for acc in ["Q9NZQ7", "P07463", "Q9NZQ7"]
    ]
    assert xr.uniprot_ids(links) == (["Q9NZQ7", "P07463"], "author")


def test_without_an_author_link_every_full_identity_full_coverage_hit_is_listed(
    parsed,
):
    """The same sequence in several species (P68246 / P68247 in the release)
    is not ranked: every accession at 100 % identity over 100 % of the chain is
    listed, so a join on any of them hits. P69905 is 100 % identical but covers
    only 95 % of the chain, so it is a fragment match and left out."""
    assert xr.uniprot_ids(parsed.for_entity("2")) == (
        ["P69906", "P69907"],
        "unspecified",
    )
    only_blast = [x for x in parsed.for_entity("2") if x.source == "blast"]
    assert xr.uniprot_ids(only_blast) == (["P69907"], "blast")
    # P01308 is deposited twice but is one accession
    no_author = [x for x in parsed.for_entity("1") if x.source != "author"]
    assert xr.uniprot_ids(no_author) == (["P01308"], "blast")


def test_uniprot_ids_are_empty_without_a_qualifying_link(parsed):
    assert xr.uniprot_ids(parsed.for_entity("3")) == ([], None)
    homolog = [x for x in parsed.for_entity("1") if x.accession == "Q00001"]
    assert xr.uniprot_ids(homolog) == ([], None)


def test_the_entitys_own_author_accession_outranks_sifts_and_entry_links():
    own = uniprot_link("P00001", "author", "Entity_db_link")
    shared = uniprot_link("P00002", "author", "Assembly_db_link")
    sifts = [
        uniprot_link(acc, "sifts", "sifts", 100.0, 100.0)
        for acc in ("P00003", "P00001")
    ]
    assert xr.uniprot_ids([shared, own, *sifts]) == (["P00001"], "author")
    # without any SIFTS link the author's accession cannot be checked and stays
    assert xr.uniprot_ids([shared, own]) == (["P00001"], "author")


def test_an_author_accession_sifts_does_not_name_is_listed_with_sifts():
    """No list of live UniProt accessions is local, so a retired or secondary
    author accession cannot be recognised. SIFTS lists one accession per PDB
    chain, so its silence is no evidence either: a live, strain-specific
    author accession (25856_1_1_1: P65118, S. aureus Mu50) may sit beside
    SIFTS's accession of another strain (Q2FW28). When SIFTS names none of the
    author's accessions, both are listed in one tier, unranked, so a join on
    any of them hits (review 2026-12-02, X3)."""
    author = uniprot_link("P65118", "author", "Entity_db_link")
    sifts = uniprot_link("Q2FW28", "sifts", "sifts", 100.0, 100.0)
    assert xr.uniprot_ids([author, sifts]) == (["P65118", "Q2FW28"], "author")
    # only the best SIFTS matches join the author's
    ortholog = uniprot_link("Q9XYZ2", "sifts", "sifts", 96.0, 100.0)
    assert xr.uniprot_ids([author, sifts, ortholog]) == (
        ["P65118", "Q2FW28"],
        "author",
    )
    # an entry-level author accession does not join: it may name a partner
    shared = uniprot_link("P00002", "author", "Assembly_db_link")
    assert xr.uniprot_ids([shared, author, sifts]) == (
        ["P65118", "Q2FW28"],
        "author",
    )


def test_an_author_accession_sifts_names_stays_alone_in_the_author_tier():
    retired = uniprot_link("Q9XYZ1", "author", "Entity_db_link")
    sifts = uniprot_link("P00003", "sifts", "sifts", 100.0, 100.0)
    # an author accession SIFTS supports keeps the author tier, alone
    live = uniprot_link("P00003", "author", "Entity_db_link")
    assert xr.uniprot_ids([retired, live, sifts]) == (["P00003"], "author")
    # support by any SIFTS link of the chain counts, not only the best match
    ortholog = uniprot_link("Q9XYZ1", "sifts", "sifts", 96.0, 100.0)
    assert xr.uniprot_ids([retired, sifts, ortholog]) == (["Q9XYZ1"], "author")


def test_sifts_outranks_an_entry_level_author_accession():
    # 6881_1_1_1: the entry-level link names the partner (bovine chymotrypsin
    # P00766); SIFTS matches the chain itself (O46162, 100 %/100 %)
    shared = uniprot_link("P00766", "author", "Related_entries")
    sifts = uniprot_link("O46162", "sifts", "sifts", 100.0, 100.0)
    assert xr.uniprot_ids([shared, sifts]) == (["O46162"], "sifts")


def test_an_entry_level_author_accession_is_used_when_nothing_else_is():
    shared = uniprot_link("P00766", "author", "Assembly_db_link")
    blast = uniprot_link("P00767", "blast", "Entity_db_link", 100.0, 100.0)
    assert xr.uniprot_ids([shared, blast]) == (["P00766"], "author")
    # ... but not for a chain of a complex: there it may name the partner
    assert xr.uniprot_ids([shared, blast], entry_level_author=False) == (
        ["P00767"],
        "blast",
    )


def test_only_the_best_sifts_matches_are_listed():
    # 18267_1_1_1: rat pol beta 100 %/100 %, human pol beta 95.8 % identical
    rat = uniprot_link("P06766", "sifts", "sifts", 100.0, 100.0)
    human = uniprot_link("P06746", "sifts", "sifts", 95.8, 100.0)
    assert xr.uniprot_ids([rat, human]) == (["P06766"], "sifts")
    # the same best match in two species (identical sequences) keeps both
    mouse = uniprot_link("P62989", "sifts", "sifts", 100.0, 100.0)
    assert xr.uniprot_ids([rat, mouse, human]) == (["P06766", "P62989"], "sifts")
    # without a full match the best one is kept
    assert xr.uniprot_ids([human]) == (["P06746"], "sifts")


COMPLEX = """data_88888

save_assembly
   _Assembly.Sf_category    assembly
   _Assembly.Sf_framecode   assembly
   _Assembly.ID             1

   loop_
      _Assembly_db_link.Author_supplied
      _Assembly_db_link.Database_code
      _Assembly_db_link.Accession_code
      _Assembly_db_link.Entry_details
      _Assembly_db_link.Assembly_ID

      yes   UNP   O00150   .   1
   stop_
save_

save_entity_1
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_1
   _Entity.ID             1
   _Entity.Type           polymer
   _Entity.Polymer_type   polypeptide(L)
save_

save_entity_2
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_2
   _Entity.ID             2
   _Entity.Type           polymer
   _Entity.Polymer_type   {second}
save_
"""


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        ("polypeptide(L)", ([], None)),  # 6874: CBP and SRC-1 share O00150
        ("polydeoxyribonucleotide", (["O00150"], "author")),  # protein-DNA
    ],
)
def test_entry_level_accessions_need_a_single_polypeptide_entity(second, expected):
    parsed = xr.parse_xrefs(pynmrstar.Entry.from_string(COMPLEX.format(second=second)))
    links = parsed.for_entity("1")
    assert [x.accession for x in links] == ["O00150"]  # xrefs keeps the link
    assert parsed.uniprot_ids(links) == expected


# --------------------------------------------------------------------------- #
# uniprot_tiers: every candidate tier, in uniprot_ids' order
# --------------------------------------------------------------------------- #


def test_uniprot_tiers_list_every_non_empty_tier_in_order():
    """The release aligns each tier's accessions to the chain and keeps the
    first tier with one that matches (trizod.bmrb.uniprot_map.choose), so
    every tier is a candidate, in the order uniprot_ids ranks them."""
    own = uniprot_link("P65118", "author", "Entity_db_link")
    best = uniprot_link("Q2FW28", "sifts", "sifts", 100.0, 100.0)
    ortholog = uniprot_link("Q9XYZ2", "sifts", "sifts", 96.0, 100.0)
    shared = uniprot_link("P00002", "author", "Assembly_db_link")
    blast = uniprot_link("P00767", "blast", "Entity_db_link", 100.0, 100.0)
    unspec = uniprot_link("P00768", "unspecified", "Entity_db_link", 100.0, 100.0)
    homolog = uniprot_link("P00769", "blast", "Entity_db_link", 60.0, 100.0)
    links = [blast, homolog, shared, ortholog, unspec, best, own]
    assert xr.uniprot_tiers(links) == [
        # SIFTS names none of the author's: listed together, the tier 'author'
        ("author", ["P65118", "Q2FW28"]),
        ("sifts", ["Q2FW28"]),
        ("author", ["P00002"]),
        ("unspecified", ["P00768", "P00767"]),
    ]
    # an entry with several polypeptide entities: no entry-level tier
    assert xr.uniprot_tiers(links, entry_level_author=False) == [
        ("author", ["P65118", "Q2FW28"]),
        ("sifts", ["Q2FW28"]),
        ("unspecified", ["P00768", "P00767"]),
    ]
    # an author accession SIFTS names stays alone in its tier
    named = uniprot_link("Q2FW28", "author", "Entity_db_link")
    assert xr.uniprot_tiers([own, named, best])[0] == ("author", ["Q2FW28"])
    assert xr.uniprot_tiers([homolog]) == []


@pytest.mark.parametrize(
    "links",
    [
        [],
        [uniprot_link("P00766", "author", "Assembly_db_link")],
        [uniprot_link("P06746", "sifts", "sifts", 95.8, 100.0)],
        [
            uniprot_link("Q9XYZ1", "author", "Entity_db_link"),
            uniprot_link("P00003", "sifts", "sifts", 100.0, 100.0),
        ],
        [
            uniprot_link("P00766", "author", "Related_entries"),
            uniprot_link("P00767", "blast", "Entity_db_link", 100.0, 100.0),
        ],
    ],
)
def test_uniprot_ids_are_the_first_tier(links):
    for entry_level in (True, False):
        tiers = xr.uniprot_tiers(links, entry_level_author=entry_level)
        first = (tiers[0][1], tiers[0][0]) if tiers else ([], None)
        assert xr.uniprot_ids(links, entry_level_author=entry_level) == first


def test_the_entry_decides_whether_entry_level_accessions_are_a_tier():
    link = uniprot_link("O00150", "author", "Assembly_db_link")
    single = xr.EntryXrefs(entry=[link], polypeptide_entities={"1"})
    pair = xr.EntryXrefs(entry=[link], polypeptide_entities={"1", "2"})
    assert single.uniprot_tiers([link]) == [("author", ["O00150"])]
    assert pair.uniprot_tiers([link]) == []


def test_confident_pdb_ids_are_exact_and_author_only(parsed):
    assert xr.confident_pdb_ids(parsed.for_entity("1")) == ["1ABC", "2XYZ", "3DEF"]


def test_records_are_plain_dicts_with_the_declared_fields(parsed):
    recs = xr.xref_records(parsed.for_entity("1"))
    assert all(list(r) == [name for name, _ in xr.XREF_FIELDS] for r in recs)


# --------------------------------------------------------------------------- #
# reading the snapshot
# --------------------------------------------------------------------------- #


def _write_entry(root, entry_id, text):
    d = root / f"bmr{entry_id}"
    d.mkdir(parents=True)
    (d / f"bmr{entry_id}_3.str").write_text(text)


def test_load_xrefs_reads_each_entry_once_and_skips_missing_files(tmp_path):
    _write_entry(tmp_path, "99999", ENTRY)
    got = xr.load_xrefs(tmp_path, ["99999", "99999", "11111"])
    assert set(got) == {"99999"}
    assert got["99999"].for_entity("1")[0].db == xr.UNIPROT


def test_the_kept_source_names_where_the_kept_accessions_come_from():
    """Tier 1 lists the author's accession beside the best SIFTS one when SIFTS
    names none of the author's. If only the SIFTS accession passes the sequence
    check, the chain's accessions come from SIFTS, so uniprot_source says so."""
    own = uniprot_link("P65118", "author", "Entity_db_link")
    best = uniprot_link("Q2FW28", "sifts", "sifts", 100.0, 100.0)
    links = [own, best]
    assert xr.kept_source("author", ["Q2FW28"], links) == "sifts"
    assert xr.kept_source("author", ["P65118"], links) == "author"
    assert xr.kept_source("author", ["Q2FW28", "P65118"], links) == "author"
    # other tiers and the search keep their label
    assert xr.kept_source("sifts", ["Q2FW28"], links) == "sifts"
    assert xr.kept_source("sequence", ["P12345"], links) == "sequence"
    assert xr.kept_source(None, [], links) is None
    # a merged author accession kept as its successor is still author evidence
    merged = [uniprot_link("P99OLD", "author", "Entity_db_link")]
    assert xr.kept_source("author", ["P37840"], merged) == "author"  # not SIFTS
    succ = {"P99OLD": ["P37840"]}.get
    assert xr.kept_source("author", ["P37840"], merged, lambda a: succ(a, [])) == (
        "author"
    )
