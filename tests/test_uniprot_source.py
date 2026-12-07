"""The dated UniProt sequence file behind the chain-to-UniProt alignment.

One gzipped TSV per UniProt release (Swiss-Prot plus every UniProtKB entry that
UniProt links to a PDB or BMRB entry, plus the accessions the snapshot names),
pinned by a SHA-256 manifest. Inactive accessions are kept with what replaced
them, so a deposited accession that UniProt merged or demerged still resolves.
"""

import gzip
import json

import pytest

from trizod.bmrb import uniprot_source as us
from trizod.provenance import file_sha256

from ._uniprot_fixtures import CAM, UBQ


def _entries():
    return [
        us.Entry("P0CG48", "reviewed", (), 9606, 3, UBQ * 4),
        us.Entry(
            "P62979",
            "reviewed",
            (),
            9606,
            2,
            UBQ + "IEPSLRQLAQKYNCDKMICRKCYARLHPRAVNCRKKKCGHTNNLRPKKKVK",
        ),
        us.Entry("A0A0B4J2F0", "unreviewed", (), 10090, 1, CAM),
        us.Entry("P62988", "demerged", ("P0CG47", "P0CG48", "P62979"), None, None, ""),
        us.Entry("P99999", "deleted", (), None, None, ""),
        us.Entry("Q8N1X9", "secondary", ("P0CG48",), None, None, ""),
    ]


@pytest.fixture
def source(tmp_path):
    d = tmp_path / "uniprot"
    us.write_source(
        d, _entries(), {"release": "2026_04", "retrieved": "2026-12-02T10:00:00Z"}
    )
    return d


def test_the_table_round_trips(source):
    got = us.read_table(source / us.TABLE)
    assert got == {e.accession: e for e in _entries()}


def test_the_same_entries_give_the_same_bytes_under_any_name(tmp_path):
    # no file name or time in the gzip header, and the order is fixed
    us.write_table(tmp_path / "a.tsv.gz", _entries())
    us.write_table(tmp_path / "b.tsv.gz", reversed(_entries()))
    assert (tmp_path / "a.tsv.gz").read_bytes() == (tmp_path / "b.tsv.gz").read_bytes()


def test_the_manifest_pins_the_table_by_sha256(source):
    manifest = json.loads((source / us.MANIFEST).read_text())
    info = manifest["files"][us.TABLE]
    assert info["sha256"] == file_sha256(source / us.TABLE)
    assert manifest["release"] == "2026_04"


def test_a_changed_table_is_refused(source):
    with gzip.open(source / us.TABLE, "at") as fh:
        fh.write("Q00001\treviewed\t\t9606\t1\tMKV\n")
    with pytest.raises(ValueError, match="sha256"):
        us.UniProtSequences.load(source)


def test_an_active_accession_resolves_to_itself(source):
    seqs = us.UniProtSequences.load(source)
    assert seqs.resolve("P0CG48") == ["P0CG48"]
    assert seqs.sequence("P0CG48") == UBQ * 4


def test_a_demerged_accession_resolves_to_its_active_successors(source):
    seqs = us.UniProtSequences.load(source)
    # P0CG47 is not in the table: a successor the file lacks is not invented
    assert seqs.resolve("P62988") == ["P0CG48", "P62979"]


def test_a_secondary_accession_resolves_to_its_primary(source):
    assert us.UniProtSequences.load(source).resolve("Q8N1X9") == ["P0CG48"]


def test_deleted_and_unknown_accessions_resolve_to_nothing(source):
    seqs = us.UniProtSequences.load(source)
    assert seqs.resolve("P99999") == []
    assert seqs.resolve("O00000") == []


def test_reviewed_entries_are_known(source):
    seqs = us.UniProtSequences.load(source)
    assert seqs.is_reviewed("P0CG48") and not seqs.is_reviewed("A0A0B4J2F0")


def test_the_search_database_holds_every_active_entry_once(source, tmp_path):
    seqs = us.UniProtSequences.load(source)
    fasta = tmp_path / "targets.fasta"
    assert seqs.write_fasta(fasta) == 3
    text = fasta.read_text()
    assert text.count(">") == 3 and ">P0CG48\n" in text and "P62988" not in text


def test_provenance_names_the_release_and_the_file(source):
    prov = us.UniProtSequences.load(source).provenance()
    assert prov["release"] == "2026_04"
    assert prov["files"][us.TABLE]["sha256"]


def test_provenance_counts_the_statuses_in_the_table(source):
    # the manifest of an earlier fetch holds no status counts
    assert "statuses" not in json.loads((source / us.MANIFEST).read_text())
    prov = us.UniProtSequences.load(source).provenance()
    assert prov["statuses"] == {
        "deleted": 1,
        "demerged": 1,
        "reviewed": 2,
        "secondary": 1,
        "unreviewed": 1,
    }


# --------------------------------------------------------------------------- #
# fetching (no network: a fake UniProt REST service)
# --------------------------------------------------------------------------- #


HEADER = "Entry\tReviewed\tOrganism (ID)\tSequence version\tSequence\n"


class FakeUniProt:
    """Answers the three kinds of request ``fetch`` sends."""

    def __init__(self):
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        headers = {"X-UniProt-Release": "2026_04"}  # as a server spells it
        if "/stream?" in url:
            body = HEADER + f"P0CG48\treviewed\t9606\t3\t{UBQ * 4}\n"
            return headers, gzip.compress(body.encode())
        if "/accessions?" in url:
            # Q8N1X9 is a secondary accession: UniProt answers with the primary
            body = HEADER + f"A0A0B4J2F0\tunreviewed\t10090\t1\t{CAM}\n"
            body += f"P0CG48\treviewed\t9606\t3\t{UBQ * 4}\n"
            return headers, body.encode()
        acc = url.rsplit("/", 1)[1].split(".")[0]
        entry = {
            "Q8N1X9": {
                "entryType": "UniProtKB reviewed (Swiss-Prot)",
                "primaryAccession": "P0CG48",
            },
            "P62988": {
                "entryType": "Inactive",
                "primaryAccession": "P62988",
                "inactiveReason": {
                    "inactiveReasonType": "DEMERGED",
                    "mergeDemergeTo": ["P0CG47", "P0CG48"],
                },
            },
            "P99999": {
                "entryType": "Inactive",
                "primaryAccession": "P99999",
                "inactiveReason": {"inactiveReasonType": "DELETED"},
            },
            # active, but the batch did not return it
            "Q9ACT1": {
                "entryType": "UniProtKB unreviewed (TrEMBL)",
                "primaryAccession": "Q9ACT1",
                "organism": {"taxonId": 562},
                "entryAudit": {"sequenceVersion": 2},
                "sequence": {"value": "MKVLAAGIV"},
            },
        }[acc]
        return headers, json.dumps(entry).encode()


def test_fetch_writes_the_query_the_extras_and_the_inactive_accessions(tmp_path):
    fake = FakeUniProt()
    manifest = us.fetch(
        tmp_path / "u",
        "2026-12-02T10:00:00Z",
        extra_accessions=[
            "A0A0B4J2F0",
            "P0CG48",
            "Q8N1X9",
            "P62988",
            "P99999",
            "Q9ACT1",
        ],
        get=fake,
    )
    got = us.read_table(tmp_path / "u" / us.TABLE)
    assert set(got) == {
        "P0CG48",
        "A0A0B4J2F0",
        "Q8N1X9",
        "P62988",
        "P99999",
        "Q9ACT1",
    }
    # an active accession looked up on its own stays active, with its sequence
    assert got["Q9ACT1"] == us.Entry("Q9ACT1", "unreviewed", (), 562, 2, "MKVLAAGIV")
    assert got["Q8N1X9"] == us.Entry("Q8N1X9", "secondary", ("P0CG48",), None, None, "")
    assert got["P62988"].status == "demerged"
    assert got["P62988"].replaced_by == ("P0CG47", "P0CG48")
    assert got["P99999"].status == "deleted"
    assert manifest["release"] == "2026_04"
    assert manifest["query"] == us.QUERY
    assert manifest["statuses"] == {
        "deleted": 1,
        "demerged": 1,
        "reviewed": 1,
        "secondary": 1,
        "unreviewed": 2,
    }
    # accessions already in the query result are not asked for again
    assert not any("P0CG48" in u for u in fake.urls if "/accessions?" in u)
    us.UniProtSequences.load(tmp_path / "u")  # the manifest verifies


def test_a_dropped_connection_is_retried(monkeypatch):
    calls = []

    class Response:
        headers = {"X-UniProt-Release": "2026_04"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            calls.append("read")
            if len(calls) == 1:
                raise TimeoutError("read timed out")  # mid-download, not a URLError
            return b"body"

    monkeypatch.setattr(us.urllib.request, "urlopen", lambda *a, **k: Response())
    monkeypatch.setattr(us.time, "sleep", lambda s: None)
    headers, body = us._http_get("https://rest.uniprot.org/x")
    assert body == b"body" and headers["x-uniprot-release"] == "2026_04"
    assert len(calls) == 2


def test_fetch_never_overwrites_a_source(source):
    with pytest.raises(FileExistsError, match="never overwritten"):
        us.fetch(source, "2026-12-02T10:00:00Z", get=FakeUniProt())
