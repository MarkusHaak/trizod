"""load_build_entries: a build's parsed entries from its pickle cache, with the
pickles of other parsing code re-parsed from the build's raw snapshot, in
memory (Supp. Fig. S3 recounts the build's filters from them)."""

import hashlib
import pickle

import pandas as pd
import pytest

from tests.conftest import BMRB_DIR, requires_bmrb_data
from trizod.figures import build_entries
from trizod.figures.build_entries import load_build_entries
from trizod.provenance import bmrb_parser_version


class Parsed:
    """Stands in for a BmrbEntry: the two stamps the loader reads off a pickle."""

    def __init__(self, id_, parser_version, source_sha256):
        self.id = id_
        self.parser_version = parser_version
        self.source_sha256 = source_sha256


def _snapshot(tmp_path, ids):
    """A raw snapshot ``bmr<ID>/bmr<ID>_3.str`` and each file's SHA-256."""
    raw, shas = tmp_path / "raw", {}
    for i in ids:
        text = f"data_{i}\n".encode()
        (raw / f"bmr{i}").mkdir(parents=True)
        (raw / f"bmr{i}" / f"bmr{i}_3.str").write_bytes(text)
        shas[i] = hashlib.sha256(text).hexdigest()
    return raw, shas


def _pickle(pkl_dir, entry):
    pkl_dir.mkdir(exist_ok=True)
    (pkl_dir / f"{entry.id}.pkl").write_bytes(pickle.dumps(entry))


def _contents(pkl_dir):
    return {p.name: p.read_bytes() for p in sorted(pkl_dir.iterdir())}


@pytest.fixture
def parser(monkeypatch):
    """Replaces the parser: records the files it is given and returns
    ``"re-parsed <ID>"`` for each, or the failures in ``parser.failed``."""

    class Fake:
        calls: list = []
        failed: dict = {}

        def __call__(self, files):
            self.calls.append(dict(files))
            ok = [i for i in files if i not in self.failed]
            frame = pd.DataFrame({"entry": [f"re-parsed {i}" for i in ok]}, index=ok)
            return frame, dict(self.failed)

    fake = Fake()
    fake.calls, fake.failed = [], {}
    monkeypatch.setattr(build_entries, "load_bmrb_entries", fake)
    return fake


def test_the_pickles_of_this_parser_are_used_as_they_are(tmp_path, parser):
    raw, shas = _snapshot(tmp_path, ["9", "10", "2"])
    for i in ("9", "10", "2"):
        _pickle(tmp_path / "pkl", Parsed(i, bmrb_parser_version(), shas[i]))

    entries, reparsed = load_build_entries(tmp_path / "pkl", raw)

    # in the order of the sorted pickle names, as S3 always read them
    assert list(entries) == ["10", "2", "9"]
    assert [e.id for e in entries.values()] == ["10", "2", "9"]
    assert reparsed == []
    assert parser.calls == []


def test_a_pickle_of_other_parsing_code_is_reparsed_and_left_as_it_is(tmp_path, parser):
    raw, shas = _snapshot(tmp_path, ["1", "2", "3"])
    pkl = tmp_path / "pkl"
    _pickle(pkl, Parsed("1", bmrb_parser_version(), shas["1"]))
    _pickle(pkl, Parsed("2", "older parser", shas["2"]))
    _pickle(pkl, Parsed("3", bmrb_parser_version(), shas["3"]))
    before = _contents(pkl)

    entries, reparsed = load_build_entries(pkl, raw)

    assert list(entries) == ["1", "2", "3"]
    assert entries["2"] == "re-parsed 2"
    assert entries["1"].id == "1"
    assert entries["3"].id == "3"
    assert reparsed == ["2"]
    assert parser.calls == [{"2": raw / "bmr2" / "bmr2_3.str"}]
    assert _contents(pkl) == before  # the build's cache is never written


def test_an_unreadable_pickle_or_one_without_a_source_hash_is_reparsed(
    tmp_path, parser
):
    raw, _ = _snapshot(tmp_path, ["1", "2"])
    pkl = tmp_path / "pkl"
    pkl.mkdir()
    (pkl / "1.pkl").write_bytes(b"not a pickle")
    _pickle(pkl, Parsed("2", None, None))  # written before the stamps existed

    entries, reparsed = load_build_entries(pkl, raw)

    assert entries == {"1": "re-parsed 1", "2": "re-parsed 2"}
    assert reparsed == ["1", "2"]


def test_skipped_ids_are_neither_loaded_nor_reparsed(tmp_path, parser):
    raw, shas = _snapshot(tmp_path, ["1", "2", "3"])
    pkl = tmp_path / "pkl"
    _pickle(pkl, Parsed("1", bmrb_parser_version(), shas["1"]))
    _pickle(pkl, Parsed("2", "older parser", shas["2"]))
    _pickle(pkl, Parsed("3", bmrb_parser_version(), shas["3"]))

    entries, reparsed = load_build_entries(pkl, raw, skip={"2", "3"})

    assert list(entries) == ["1"]
    assert reparsed == []
    assert parser.calls == []


def test_a_file_other_than_the_one_the_build_parsed_stops(tmp_path, parser):
    raw, _ = _snapshot(tmp_path, ["2"])
    _pickle(tmp_path / "pkl", Parsed("2", "older parser", "0" * 64))

    with pytest.raises(SystemExit, match=r"differ.*\['2'\]"):
        load_build_entries(tmp_path / "pkl", raw)
    assert parser.calls == []


def test_a_stale_entry_missing_from_the_snapshot_stops(tmp_path, parser):
    raw, shas = _snapshot(tmp_path, ["1"])
    _pickle(tmp_path / "pkl", Parsed("2", "older parser", shas["1"]))

    with pytest.raises(SystemExit, match=r"no file.*\['2'\]"):
        load_build_entries(tmp_path / "pkl", raw)
    assert parser.calls == []


def test_an_entry_that_no_longer_parses_stops(tmp_path, parser):
    raw, shas = _snapshot(tmp_path, ["2"])
    _pickle(tmp_path / "pkl", Parsed("2", "older parser", shas["2"]))
    parser.failed = {"2": "ValueError: unreadable loop"}

    with pytest.raises(SystemExit, match=r"no longer parse.*unreadable loop"):
        load_build_entries(tmp_path / "pkl", raw)


@requires_bmrb_data
def test_a_stale_pickle_is_reparsed_by_the_current_parser(tmp_path):
    """The real parser: a pickle stamped by other parsing code comes back
    parsed by this one, from the same file."""
    from pandarallel import pandarallel

    from trizod.bmrb.bmrb import BmrbEntry

    entry_id = "4493"
    if not (BMRB_DIR / f"bmr{entry_id}" / f"bmr{entry_id}_3.str").exists():
        pytest.skip(f"BMRB entry {entry_id} not on disk")
    pandarallel.initialize(verbose=0, nb_workers=1)
    old = BmrbEntry(entry_id, BMRB_DIR / f"bmr{entry_id}")
    old.parser_version = "older parser"
    (tmp_path / "pkl").mkdir()
    (tmp_path / "pkl" / f"{entry_id}.pkl").write_bytes(pickle.dumps(old))

    entries, reparsed = load_build_entries(tmp_path / "pkl", BMRB_DIR)

    assert reparsed == [entry_id]
    new = entries[entry_id]
    assert isinstance(new, BmrbEntry)
    assert new.parser_version == bmrb_parser_version()
    assert new.source_sha256 == old.source_sha256
    assert new.get_peptide_shifts().keys() == old.get_peptide_shifts().keys()
