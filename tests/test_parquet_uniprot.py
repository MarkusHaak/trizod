"""The chain-to-UniProt mapping in the release Parquet (``--uniprot-source``).

Every candidate accession of a chain's evidence tiers (``xrefs.uniprot_tiers``)
is aligned to the chain (``uniprot_map.choose``); the chains left without one
are searched against the same dated UniProt file, ONCE for the whole build
(``uniprot_search.UniProtMapping``), and their hits aligned under a stricter
identity.
``uniprot_ids`` / ``uniprot_source`` come from that choice, and three columns
say how well the chain matches ``uniprot_ids[0]`` and where each residue sits
in it. Without ``--uniprot-source`` the build is what it was: the first tier,
unchecked, and the three columns null.
"""

import functools
import json
import shutil

import pytest

from trizod.bmrb import uniprot_map as um
from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xrefs as xr
from trizod.dataset import uniprot_search as usr

from ._release_fixtures import load_builder
from ._uniprot_fixtures import ASYN, CAM, LYSO, asyn_cam_seqs, mutate, uniprot_link
from .test_parquet_columns import _XREF_ENTRY, _record, _write_bundle

builder = load_builder()

requires_mmseqs = pytest.mark.skipif(
    shutil.which("mmseqs") is None, reason="mmseqs binary not found in PATH"
)

NEW_COLUMNS = [
    ("uniprot_identity", "float32"),
    ("uniprot_coverage", "float32"),
    ("uniprot_positions", "list<int32>"),
]
CONSTRUCT = "GSHM" + ASYN[:100]  # a tag, then alpha-synuclein 1-100
VARIANT = mutate(mutate(ASYN, 30, "P"), 53, "T")  # A30P / A53T


def _chain(entry_id, seq):
    n = len(seq)
    return _record(
        entry_id,
        f"{entry_id}_1_1_1",
        seq=seq,
        k=[3] * n,
        zscores=[1.0] * n,
        gscores=[0.5] * n,
    )


@pytest.fixture
def seqs():
    return asyn_cam_seqs()


class FakeSearch:
    """Stands in for ``uniprot_search.search``: records its queries and
    proposes ``hits`` (UPPER-case sequence -> accessions)."""

    def __init__(self, hits=None):
        self.hits = hits or {}
        self.calls = []

    def __call__(self, chains, seqs, workdir):
        queries = list(dict.fromkeys(s.upper() for s in chains))
        self.calls.append(queries)
        return {q: self.hits[q] for q in queries if q in self.hits}


@pytest.fixture
def mapped(tmp_path):
    """A bundle of five chains and their links:

    * 10001: a tagged construct linked to its own protein (author);
    * 10002: calmodulin linked to a partner's accession (as BMRB 6023), the
      search finds calmodulin;
    * 10003: lysozyme, no link, the search finds nothing;
    * 10004: a double mutant linked to an accession missing from the file and
      to a merged one (which stands for its successor);
    * 99999: an entry that was not read.
    """
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _chain("10001", CONSTRUCT),
            _chain("10002", CAM),
            _chain("10003", LYSO),
            _chain("10004", VARIANT),
            _chain("99999", ASYN),
        ],
    )

    def entry(*links):
        return xr.EntryXrefs(entity={"1": list(links)}, polypeptide_entities={"1"})

    xrefs = {
        "10001": entry(uniprot_link("P37840")),
        "10002": entry(uniprot_link("P37840")),
        "10003": entry(),
        "10004": entry(uniprot_link("Q00000"), uniprot_link("P99OLD")),
    }
    return bundle, xrefs


def _row(cols, chain_id):
    i = cols["id"].index(chain_id)
    return {name: values[i] for name, values in cols.items()}


# --------------------------------------------------------------------------- #
# the column contract
# --------------------------------------------------------------------------- #


def test_the_mapping_columns_are_declared_next_to_uniprot_source():
    declared = [(c.name, c.arrow) for c in builder.COLUMNS]
    i = declared.index(("uniprot_source", "string"))
    assert declared[i + 1 : i + 4] == NEW_COLUMNS
    for name, _ in NEW_COLUMNS:
        assert builder.COLUMN_DOCS[name].nullable, name


def test_the_xrefs_doc_states_the_alignment_check_and_the_search():
    doc = builder.XREFS_DOC
    assert "'sequence'" in doc
    for value in (
        um.MIN_IDENTITY,
        um.MIN_COVERAGE,
        um.SEARCH_MIN_IDENTITY,
    ):
        assert f"{value:g} %" in doc, value
    assert f"{um.MIN_ALIGNED} " in doc
    for name, _ in NEW_COLUMNS:
        assert name in doc, name


# --------------------------------------------------------------------------- #
# the choice per chain
# --------------------------------------------------------------------------- #


def test_linked_accessions_are_checked_and_unlinked_chains_searched(mapped, seqs):
    bundle, xrefs = mapped
    search = FakeSearch({CAM: ["P0DP23", "P37840"], LYSO.upper(): []})
    mapping = usr.UniProtMapping(seqs, search=search)
    cols = builder.collect_columns(bundle, None, xrefs=xrefs, uniprot=mapping)

    construct = _row(cols, "10001_1_1_1")
    assert construct["uniprot_ids"] == ["P37840"]
    assert construct["uniprot_source"] == "author"
    assert construct["uniprot_identity"] == 100.0
    assert construct["uniprot_coverage"] == pytest.approx(100 * 100 / 104)
    assert construct["uniprot_positions"] == [None] * 4 + list(range(1, 101))

    # the partner's accession does not align: the search's calmodulin does
    cam = _row(cols, "10002_1_1_1")
    assert cam["uniprot_ids"] == ["P0DP23"]
    assert cam["uniprot_source"] == um.SEARCH_SOURCE == "sequence"
    assert cam["uniprot_positions"] == list(range(1, len(CAM) + 1))
    assert [x["accession"] for x in cam["xrefs"]] == ["P37840"]  # xrefs keeps it

    lyso = _row(cols, "10003_1_1_1")
    assert (lyso["uniprot_ids"], lyso["uniprot_source"]) == ([], None)
    for name, _ in NEW_COLUMNS:
        assert lyso[name] is None, name

    # the merged accession stands for its successor; a substitution keeps its
    # position and lowers identity only
    variant = _row(cols, "10004_1_1_1")
    assert variant["uniprot_ids"] == ["P37840"]
    assert variant["uniprot_source"] == "author"
    assert variant["uniprot_identity"] == pytest.approx(100 * 138 / 140)
    assert variant["uniprot_coverage"] == 100.0
    assert variant["uniprot_positions"] == list(range(1, 141))

    # an entry that was not read stays null, and is not searched
    unread = _row(cols, "99999_1_1_1")
    for name in ("uniprot_ids", "uniprot_source", *(n for n, _ in NEW_COLUMNS)):
        assert unread[name] is None, name


def test_the_search_runs_once_over_the_chains_without_a_kept_accession(mapped, seqs):
    bundle, xrefs = mapped
    search = FakeSearch()
    mapping = usr.UniProtMapping(seqs, search=search)
    _, report = builder.collect(bundle, None, xrefs=xrefs, uniprot=mapping)
    assert len(search.calls) == 1
    assert sorted(search.calls[0]) == sorted([CAM, LYSO])
    assert (report.searched, report.with_hits) == (2, 0)


def test_a_linked_accession_missing_from_the_file_is_reported(mapped, seqs):
    bundle, xrefs = mapped
    mapping = usr.UniProtMapping(seqs, search=FakeSearch())
    _, report = builder.collect(bundle, None, xrefs=xrefs, uniprot=mapping)
    assert report.missing == ("Q00000",)
    assert report.sequences_record()["missing_accessions"] == 1


def test_without_a_uniprot_file_the_first_tier_is_kept_unchecked(mapped):
    bundle, xrefs = mapped
    cols = builder.collect_columns(bundle, None, xrefs=xrefs)
    assert _row(cols, "10002_1_1_1")["uniprot_ids"] == ["P37840"]
    assert _row(cols, "10004_1_1_1")["uniprot_ids"] == ["Q00000", "P99OLD"]
    for name, _ in NEW_COLUMNS:
        assert all(v is None for v in cols[name]), name


def test_the_first_tier_with_a_matching_accession_wins(tmp_path, seqs):
    """A chain whose own author link names a partner keeps the best SIFTS
    accession of its structure instead (tier 2), not a search hit."""
    bundle = _write_bundle(tmp_path / "bundle", records=[_chain("10005", ASYN)])
    links = [
        uniprot_link("P0DP23"),
        uniprot_link("P0DP23", "sifts", "sifts", 50.0, 100.0),  # SIFTS names it too
        uniprot_link("P37840", "sifts", "sifts", 100.0, 100.0),
    ]
    entry = xr.EntryXrefs(entity={"1": links}, polypeptide_entities={"1"})
    assert entry.uniprot_tiers(links) == [
        ("author", ["P0DP23"]),
        ("sifts", ["P37840"]),
    ]
    search = FakeSearch()
    mapping = usr.UniProtMapping(seqs, search=search)
    cols, report = builder.collect(
        bundle, None, xrefs={"10005": entry}, uniprot=mapping
    )
    assert cols["uniprot_ids"] == [["P37840"]]
    assert cols["uniprot_source"] == ["sifts"]
    assert search.calls == []
    assert report.mmseqs_version is None  # nothing searched


# --------------------------------------------------------------------------- #
# the file: types, provenance, the missing-accession list
# --------------------------------------------------------------------------- #


def test_the_mapping_round_trips_and_is_recorded(mapped, seqs, tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    bundle, xrefs = mapped
    seqs.manifest = {"release": "2099_01", "retrieved": "2099-01-01T00:00:00Z"}
    mapping = usr.UniProtMapping(seqs, search=FakeSearch({CAM: ["P0DP23"]}))
    out = tmp_path / "trizod_dataset.parquet"
    builder.build(bundle, out, None, xrefs=xrefs, uniprot=mapping)

    table = pq.read_table(out)
    schema = table.schema
    assert schema.field("uniprot_identity").type == pa.float32()
    assert schema.field("uniprot_coverage").type == pa.float32()
    assert schema.field("uniprot_positions").type == pa.list_(pa.int32())
    (row,) = [r for r in table.to_pylist() if r["id"] == "10001_1_1_1"]
    assert row["uniprot_positions"] == [None] * 4 + list(range(1, 101))

    meta = schema.metadata
    recorded = json.loads(meta[b"uniprot_sequences"])
    assert recorded["release"] == "2099_01"
    assert recorded["missing_accessions"] == 1
    search = json.loads(meta[b"uniprot_search"])
    assert "mmseqs_version" in search
    assert search["sequences_searched"] == 2
    assert search["options"][: len(["-s", "7.5"])] == ["-s", "7.5"]
    missing = out.with_name("trizod_dataset.uniprot_missing.txt")
    assert missing.read_text() == "Q00000\n"


def test_a_build_without_the_mapping_says_so(mapped, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    bundle, xrefs = mapped
    out = tmp_path / "trizod_dataset.parquet"
    builder.build(bundle, out, None, xrefs=xrefs)
    meta = pq.read_schema(out).metadata
    assert meta[b"uniprot_sequences"].startswith(b"none")
    assert meta[b"uniprot_search"].startswith(b"none")
    assert not out.with_name("trizod_dataset.uniprot_missing.txt").exists()


# --------------------------------------------------------------------------- #
# the command line
# --------------------------------------------------------------------------- #


@pytest.fixture
def cli_inputs(tmp_path):
    """A bundle of entry 12345 (entity 1 links P04156, entity 2 nothing), its
    snapshot file, and a dated UniProt folder where P04156 is alpha-synuclein."""
    bmrb = tmp_path / "bmrb"
    (bmrb / "bmr12345").mkdir(parents=True)
    (bmrb / "bmr12345" / "bmr12345_3.str").write_text(_XREF_ENTRY)
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            {**_chain("12345", ASYN), "ID": "12345_1_1_1", "entityID": "1"},
            {**_chain("12345", CAM), "ID": "12345_1_2_2", "entityID": "2"},
        ],
    )
    source = tmp_path / "uniprot" / "2099-01-01"
    us.write_source(
        source,
        [
            us.Entry("P04156", "reviewed", (), 9606, 1, ASYN),
            us.Entry("P0DP23", "reviewed", (), 9606, 1, CAM),
        ],
        {"release": "2099_01", "retrieved": "2099-01-01T00:00:00Z"},
    )
    base = [
        "--in-bundle", str(bundle),
        "--skip-composition",
        "--skip-chezod-overlap",
        "--bmrb-dir", str(bmrb),
    ]  # fmt: skip
    return base, source, tmp_path


def test_the_cli_maps_with_the_dated_uniprot_folder(cli_inputs, monkeypatch):
    pq = pytest.importorskip("pyarrow.parquet")
    base, source, tmp_path = cli_inputs
    search = FakeSearch({CAM: ["P0DP23"]})
    monkeypatch.setattr(usr, "search", search)
    out = tmp_path / "out" / "trizod_dataset.parquet"
    builder.main([*base, "--out", str(out), "--uniprot-source", str(source)])
    rows = {r["id"]: r for r in pq.read_table(out).to_pylist()}
    assert rows["12345_1_1_1"]["uniprot_ids"] == ["P04156"]
    assert rows["12345_1_1_1"]["uniprot_source"] == "author"
    assert rows["12345_1_2_2"]["uniprot_ids"] == ["P0DP23"]
    assert rows["12345_1_2_2"]["uniprot_source"] == "sequence"
    assert search.calls == [[CAM]]
    meta = pq.read_schema(out).metadata
    assert json.loads(meta[b"uniprot_sequences"])["release"] == "2099_01"
    # P01308 (the blast hit of entity 1) is a candidate the file lacks
    missing = out.with_name("trizod_dataset.uniprot_missing.txt")
    assert missing.read_text() == "P01308\n"


@pytest.mark.parametrize(
    ("folder", "flags", "message"),
    [
        ("not_a_source", [], "no UniProt source in"),
        ("source", ["--skip-xrefs"], "drop --skip-xrefs"),
    ],
    ids=["folder-without-manifest", "with-skip-xrefs"],
)
def test_the_cli_refuses_a_uniprot_folder_it_cannot_use(
    cli_inputs, capsys, folder, flags, message
):
    base, source, tmp_path = cli_inputs
    folders = {"not_a_source": tmp_path, "source": source}
    out = tmp_path / "x.parquet"
    with pytest.raises(SystemExit) as exited:
        builder.main(
            [*base, "--out", str(out), "--uniprot-source", str(folders[folder]), *flags]
        )
    assert exited.value.code == 2  # a usage error, before anything is built
    assert message in capsys.readouterr().err
    assert not out.exists()


# --------------------------------------------------------------------------- #
# with MMseqs2
# --------------------------------------------------------------------------- #


@requires_mmseqs
def test_the_real_search_maps_an_unlinked_construct(tmp_path, seqs):
    bundle = _write_bundle(
        tmp_path / "bundle", records=[_chain("10006", "GSHM" + CAM[10:140])]
    )
    xrefs = {"10006": xr.EntryXrefs(entity={"1": []}, polypeptide_entities={"1"})}
    mapping = usr.UniProtMapping(seqs, functools.partial(usr.search, threads=1))
    cols, report = builder.collect(bundle, None, xrefs=xrefs, uniprot=mapping)
    assert cols["uniprot_ids"] == [["P0DP23"]]
    assert cols["uniprot_source"] == ["sequence"]
    assert cols["uniprot_positions"][0] == [None] * 4 + list(range(11, 141))
    assert report.mmseqs_version
