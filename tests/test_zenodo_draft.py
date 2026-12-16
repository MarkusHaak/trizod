"""scripts/release/zenodo_draft.py against a fake Zenodo (no network).

Two guarantees: a bad path changes nothing on Zenodo (a joined path once deleted
a draft file and then failed to upload), and the record page opens on README.md.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "zenodo_draft", ROOT / "scripts" / "release" / "zenodo_draft.py"
)
zd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(zd)

DRAFT = 42
DEPOSITION = f"{zd.API}/deposit/depositions/{DRAFT}"
RECORD_DRAFT = f"{zd.API}/records/{DRAFT}/draft"


class _Resp:
    def __init__(self, data, status=200):
        self._data, self.status_code = data, status
        self.ok, self.content, self.text = status < 400, b"{}", json.dumps(data)

    def json(self):
        return self._data


class FakeZenodo:
    """Answers the routes it is given and records every request."""

    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def _send(self, method, url, **kw):
        self.calls.append((method, url, kw))
        if (method, url) not in self.routes:
            raise AssertionError(f"unexpected request {method} {url}")
        answer = self.routes[(method, url)]
        return _Resp(answer(kw) if callable(answer) else answer)

    def get(self, url, **kw):
        return self._send("GET", url, **kw)

    def put(self, url, **kw):
        return self._send("PUT", url, **kw)

    def delete(self, url, **kw):
        return self._send("DELETE", url, **kw)

    def post(self, url, **kw):
        return self._send("POST", url, **kw)


def _deposition(*names):
    return {
        "id": DRAFT,
        "submitted": False,
        "links": {"bucket": "https://bucket", "self": DEPOSITION},
        "metadata": {},
        "files": [
            {"filename": n, "links": {"self": f"{DEPOSITION}/files/{n}"}} for n in names
        ],
    }


def test_replace_files_with_a_missing_path_changes_nothing(tmp_path):
    (tmp_path / "README.md").write_text("x")
    joined = Path(f"{tmp_path / 'README.md'} {tmp_path / 'SHA256SUMS'}")
    zen = FakeZenodo({("GET", DEPOSITION): _deposition("README.md", "SHA256SUMS")})
    with pytest.raises(SystemExit, match="each path as its own argument"):
        zd.replace_files(zen, DRAFT, [tmp_path / "README.md", joined], dry=False)
    assert zen.calls == []


def test_fill_with_an_empty_folder_changes_nothing(tmp_path):
    meta = tmp_path / "zenodo.json"
    meta.write_text(json.dumps({"title": "t", "version": "0"}))
    (tmp_path / "empty").mkdir()
    zen = FakeZenodo({("GET", DEPOSITION): _deposition("README.md")})
    with pytest.raises(SystemExit, match="no files"):
        zd.fill(zen, DRAFT, tmp_path / "empty", None, upload_files=True, meta=meta)
    assert zen.calls == []


def test_set_default_preview_sends_readme_and_the_licence_by_id():
    metadata = {
        "title": "TriZOD",
        "rights": [{"id": "cc-by-4.0", "icon": "cc-by-icon", "title": {"en": "CC BY"}}],
    }
    record = {
        "id": DRAFT,
        "is_published": False,
        "access": {"record": "public"},
        "metadata": metadata,
        "pids": {"doi": {"identifier": "10.5281/zenodo.42"}},
        "custom_fields": {},
        "files": {"enabled": True, "order": []},
        "links": {"self": RECORD_DRAFT},
    }
    sent = {}

    def put(kw):
        sent.update(json.loads(kw["data"]))
        return {**record, "files": sent["files"]}

    zen = FakeZenodo({("GET", RECORD_DRAFT): record, ("PUT", RECORD_DRAFT): put})
    zd.set_default_preview(zen, DRAFT)
    assert sent["files"] == {"enabled": True, "default_preview": "README.md"}
    assert sent["metadata"]["rights"] == [{"id": "cc-by-4.0"}]
    assert sent["metadata"]["title"] == "TriZOD"
    assert sent["pids"] == record["pids"] and sent["access"] == record["access"]
    assert "links" not in sent and "id" not in sent


def _creator(name, *affiliations):
    return {
        "person_or_org": {"type": "personal", "name": name},
        "affiliations": [{"name": a} for a in affiliations],
    }


def test_split_affiliations_gives_one_entry_per_institution():
    """.zenodo.json joins a person's affiliations with "; " (the legacy deposit
    API takes one string); the record lists each institution on its own, in
    order, so that the record numbers an institution once for all its authors."""
    ror = {"id": "02kkvpp62"}
    creators = [
        _creator("A, B", "Uni X; Lab Y"),
        _creator("C, D", "Lab Y", "Lab Y; Uni Z"),
        {**_creator("E, F"), "affiliations": [ror]},
    ]
    split = zd.split_affiliations(creators)
    assert [[a.get("name") for a in c["affiliations"]] for c in split] == [
        ["Uni X", "Lab Y"],
        ["Lab Y", "Uni Z"],
        [None],
    ]
    assert split[2]["affiliations"] == [ror]
    assert split[0]["person_or_org"] == creators[0]["person_or_org"]
    assert creators[0]["affiliations"] == [{"name": "Uni X; Lab Y"}]  # not changed


def test_split_affiliations_drops_a_repeat_within_one_string():
    split = zd.split_affiliations([_creator("A, B", "Uni X; Uni X; Lab Y")])
    assert [a["name"] for a in split[0]["affiliations"]] == ["Uni X", "Lab Y"]


def test_set_default_preview_sends_one_affiliation_per_institution():
    record = {
        "is_published": False,
        "metadata": {"title": "TriZOD", "creators": [_creator("A, B", "X; Y")]},
        "files": {"enabled": True},
    }
    sent = {}

    def put(kw):
        sent.update(json.loads(kw["data"]))
        return record

    zen = FakeZenodo({("GET", RECORD_DRAFT): record, ("PUT", RECORD_DRAFT): put})
    zd.set_default_preview(zen, DRAFT)
    assert sent["metadata"]["creators"][0]["affiliations"] == [
        {"name": "X"},
        {"name": "Y"},
    ]


def test_fill_splits_affiliations_also_without_a_readme(tmp_path):
    """fill sets the metadata through the legacy deposit API, which joins the
    affiliations again; it then splits them in the records API even when the
    draft has no README.md to preview (and leaves the preview alone)."""
    meta = tmp_path / "zenodo.json"
    meta.write_text(json.dumps({"title": "t", "version": "0"}))
    record = {
        "is_published": False,
        "pids": {"doi": {"identifier": "10.5281/zenodo.42"}},
        "metadata": {"title": "t", "creators": [_creator("A, B", "X; Y")]},
        "files": {"enabled": True},
    }
    sent = {}

    def put(kw):
        sent.update(json.loads(kw["data"]))
        return record

    zen = FakeZenodo(
        {
            ("GET", DEPOSITION): _deposition("data.parquet"),
            ("PUT", DEPOSITION): _deposition("data.parquet"),
            ("GET", RECORD_DRAFT): record,
            ("PUT", RECORD_DRAFT): put,
        }
    )
    zd.fill(zen, DRAFT, tmp_path, None, upload_files=False, meta=meta)
    assert sent["metadata"]["creators"][0]["affiliations"] == [
        {"name": "X"},
        {"name": "Y"},
    ]
    assert sent["files"] == {"enabled": True}


def test_set_default_preview_refuses_a_published_record():
    zen = FakeZenodo({("GET", RECORD_DRAFT): {"is_published": True, "metadata": {}}})
    with pytest.raises(SystemExit, match="published"):
        zd.set_default_preview(zen, DRAFT)
    assert [c[0] for c in zen.calls] == ["GET"]


def test_a_dry_run_new_version_checks_the_files_and_sends_nothing(
    tmp_path, monkeypatch, capsys
):
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "README.md").write_text("x")
    (folder / "croissant.json").write_text(json.dumps({"version": "9.9.9"}))
    (folder / "SHA256SUMS").write_text(
        "".join(
            f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n"
            for name in ("README.md", "croissant.json")
        )
    )
    meta = tmp_path / "zenodo.json"
    meta.write_text(json.dumps({"title": "TriZOD", "version": "9.9.9"}))
    monkeypatch.setattr(zd, "_session", lambda: pytest.fail("a dry run connected"))
    zd.main(
        ["new-version", "--record", "1", "--files", str(folder), "--dry-run"]
        + ["--metadata", str(meta)]
    )
    out = capsys.readouterr().out
    assert "new version of record 1: 3 files" in out
    assert "dry run: nothing sent" in out


def test_a_folder_without_croissant_json_changes_nothing(tmp_path):
    """The release version is read from croissant.json; a folder without one
    (but with a consistent SHA256SUMS) stops with the usual message instead of
    a KeyError traceback."""
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "README.md").write_text("x")
    digest = hashlib.sha256(b"x").hexdigest()
    (folder / "SHA256SUMS").write_text(f"{digest}  README.md\n")
    with pytest.raises(SystemExit, match=r"croissant\.json.*Nothing was changed"):
        zd.release_files(folder, "9.9.9")


def _release_folder(tmp_path, sums_text: str):
    """A release folder with README.md and croissant.json (version 9.9.9) and the
    given SHA256SUMS text; ``{readme}`` and ``{croissant}`` stand for their hashes."""
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "README.md").write_text("x")
    (folder / "croissant.json").write_text('{"version": "9.9.9"}')
    digests = {
        key: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for key, name in (("readme", "README.md"), ("croissant", "croissant.json"))
    }
    (folder / "SHA256SUMS").write_text(sums_text.format(**digests))
    return folder


def test_a_malformed_sha256sums_line_changes_nothing(tmp_path):
    """A SHA256SUMS line without the two-space separator stops with the usual
    message, naming the line, instead of a ValueError traceback."""
    folder = _release_folder(
        tmp_path, "{croissant}  croissant.json\n{readme} README.md\n"
    )
    with pytest.raises(
        SystemExit, match=r"SHA256SUMS line 2 .*README\.md.*Nothing was changed"
    ):
        zd.release_files(folder, "9.9.9")


def test_blank_lines_in_sha256sums_are_ignored(tmp_path):
    """A blank line lists no file, so it is skipped, not reported."""
    folder = _release_folder(
        tmp_path, "{croissant}  croissant.json\n\n{readme}  README.md\n\n"
    )
    names = [p.name for p in zd.release_files(folder, "9.9.9")]
    assert names == ["README.md", "SHA256SUMS", "croissant.json"]


def test_replacing_the_readme_sets_it_as_the_preview_again(tmp_path, monkeypatch):
    readme = tmp_path / "README.md"
    readme.write_text("x")
    zen = FakeZenodo(
        {
            ("GET", DEPOSITION): _deposition("README.md"),
            ("DELETE", f"{DEPOSITION}/files/README.md"): {},
        }
    )
    previews = []
    monkeypatch.setattr(zd, "upload", lambda s, d, paths, dry: None)
    monkeypatch.setattr(zd, "show", lambda s, draft: _deposition("README.md"))
    monkeypatch.setattr(zd, "set_default_preview", lambda s, d: previews.append(d))
    zd.replace_files(zen, DRAFT, [readme], dry=False)
    assert previews == [DRAFT]


# A record of its own (the code's software record), not a version of another.

DEPOSITIONS = f"{zd.API}/deposit/depositions"
TAG_URL = "https://github.com/MarkusHaak/trizod/tree/v9.9.9"


def _software(tmp_path):
    """A source archive and the metadata of its record."""
    archive = tmp_path / "trizod-v9.9.9.zip"
    archive.write_bytes(b"PK source")
    meta = tmp_path / "software.json"
    meta.write_text(
        json.dumps(
            {"title": "TriZOD code", "version": "9.9.9", "upload_type": "software"}
        )
    )
    return archive, meta


def test_new_record_creates_a_record_uploads_the_files_and_reserves_a_doi(tmp_path):
    archive, meta = _software(tmp_path)
    created = {}

    def create(kw):
        created.update(kw["json"])
        return _deposition()

    md5 = hashlib.md5(archive.read_bytes()).hexdigest()
    zen = FakeZenodo(
        {
            ("POST", DEPOSITIONS): create,
            ("PUT", f"https://bucket/{archive.name}"): {"checksum": f"md5:{md5}"},
            ("GET", RECORD_DRAFT): {"pids": {}},
            ("POST", f"{RECORD_DRAFT}/pids/doi"): {
                "pids": {"doi": {"identifier": "10.5281/zenodo.42"}}
            },
            ("GET", DEPOSITION): _deposition(archive.name),
        }
    )

    doi = zd.new_record(zen, [archive], meta, TAG_URL, dry=False)

    assert doi == "10.5281/zenodo.42"
    md = created["metadata"]
    assert md["upload_type"] == "software"
    assert md["version"] == "9.9.9"
    assert md["prereserve_doi"] is True
    assert {"identifier": TAG_URL, "relation": "isSupplementTo"}.items() <= (
        md["related_identifiers"][0].items()
    )
    # a record of its own: no other record is versioned
    assert not any("/versions" in url for _, url, _ in zen.calls)


def test_new_record_with_a_missing_path_changes_nothing(tmp_path):
    archive, meta = _software(tmp_path)
    zen = FakeZenodo({})
    with pytest.raises(SystemExit, match="each path as its own argument"):
        zd.new_record(zen, [archive, tmp_path / "missing.zip"], meta, None, dry=False)
    assert zen.calls == []


def test_a_dry_run_new_record_checks_the_files_and_sends_nothing(
    tmp_path, monkeypatch, capsys
):
    archive, meta = _software(tmp_path)
    monkeypatch.setattr(zd, "_session", lambda: pytest.fail("a dry run connected"))
    zd.main(["new-record", "--metadata", str(meta), "--dry-run", str(archive)])
    out = capsys.readouterr().out
    assert "new record: 1 file" in out
    assert "dry run: nothing sent" in out


def test_new_record_needs_its_own_metadata_file(tmp_path, monkeypatch, capsys):
    """The default, .zenodo.json, describes the dataset: a new record from it
    would start a second dataset concept, so new-record has no default."""
    archive, _ = _software(tmp_path)
    monkeypatch.setattr(zd, "_session", lambda: pytest.fail("connected"))
    with pytest.raises(SystemExit):
        zd.main(["new-record", str(archive)])
    assert "the following arguments are required: --metadata" in capsys.readouterr().err


def test_the_software_metadata_states_the_code_version_and_mit():
    import tomllib

    data = json.loads(
        (ROOT / "scripts" / "release" / "zenodo_software.json").read_text()
    )
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert data["upload_type"] == "software"
    assert data["license"] == "mit"
    assert data["version"] == pyproject["project"]["version"]
    assert [c["name"] for c in data["creators"]] == ["Haak, Markus", "Senoner, Tobias"]
