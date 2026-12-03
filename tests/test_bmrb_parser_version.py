"""A pickled ``BmrbEntry`` from older parsing code is re-parsed, not reused.

``tmp/bmrb_entries/<id>.pkl`` caches the parsed object, not the file. When the
parser learns a new field -- ``_Sample.Solvent_system`` in 2026-10 -- every
pickle written before that simply lacks the attribute, and a re-filter on the
warm cache would either crash on it or (with a ``getattr`` default) silently
filter as if no sample declared a solvent system. The entry therefore carries
the version of the parsing code that produced it, and the loader treats any
other version as a cache miss.
"""

import pickle
import shutil

import pandas as pd
import pytest

import trizod.pipeline as pipeline
from tests.conftest import requires_bmrb_data
from trizod import paths
from trizod.bmrb import bmrb
from trizod.provenance import bmrb_parser_version, file_sha256


class _Stale:
    """A pickled entry from before the version stamp existed."""

    id = "1"


class _Current:
    """An entry of parser ``version``, parsed from ``source``."""

    id = "1"

    def __init__(self, version, source=None):
        self.parser_version = version
        self.source_sha256 = None if source is None else file_sha256(source)


def _pickle(path, obj):
    with path.open("wb") as fh:
        pickle.dump(obj, fh)
    return path


def test_parser_version_is_a_stable_short_digest():
    version = bmrb_parser_version()
    assert isinstance(version, str) and len(version) == 12
    assert bmrb_parser_version() == version


def test_current_pickle_is_reused(tmp_path):
    fp = _pickle(tmp_path / "1.pkl", _Current(bmrb_parser_version()))
    entry = pipeline.load_cached_entry(fp)
    assert isinstance(entry, _Current)


def test_unstamped_pickle_is_a_miss(tmp_path):
    fp = _pickle(tmp_path / "1.pkl", _Stale())
    assert pipeline.load_cached_entry(fp) is None


def test_pickle_from_other_parsing_code_is_a_miss(tmp_path):
    fp = _pickle(tmp_path / "1.pkl", _Current("0123456789ab"))
    assert pipeline.load_cached_entry(fp) is None


def test_missing_or_corrupt_pickle_is_a_miss(tmp_path):
    assert pipeline.load_cached_entry(tmp_path / "absent.pkl") is None
    corrupt = tmp_path / "corrupt.pkl"
    corrupt.write_bytes(b"not a pickle")
    assert pipeline.load_cached_entry(corrupt) is None


def test_pickle_of_another_version_of_the_file_is_a_miss(tmp_path):
    source = tmp_path / "bmr1_3.str"
    source.write_text("as deposited")
    digest = file_sha256(source)
    recorded = _pickle(
        tmp_path / "recorded.pkl", _Current(bmrb_parser_version(), source)
    )
    assert pipeline.load_cached_entry(recorded, source) is not None
    # a digest the caller has computed already is not computed again
    assert pipeline.load_cached_entry(recorded, source_sha256=digest) is not None
    source.write_text("revised")
    assert pipeline.load_cached_entry(recorded, source) is None
    assert (
        pipeline.load_cached_entry(recorded, source_sha256=file_sha256(source)) is None
    )
    source.unlink()
    assert pipeline.load_cached_entry(recorded, source) is None


def _serial_apply(self, func, axis=0, **kwargs):
    return self.apply(func, axis=axis, **kwargs)


def test_load_bmrb_entries_reparses_a_stale_pickle(tmp_path, monkeypatch):
    """Stale and current pickles side by side: only the stale one is re-parsed."""
    cache = tmp_path / "cache"
    (cache / "bmrb_entries").mkdir(parents=True)
    bmrb_files = {"1": tmp_path / "bmr1_3.str", "2": tmp_path / "bmr2_3.str"}
    for fp in bmrb_files.values():
        fp.write_text(fp.name)
    _pickle(cache / "bmrb_entries" / "1.pkl", _Stale())
    current = _Current(bmrb_parser_version(), bmrb_files["2"])
    _pickle(cache / "bmrb_entries" / "2.pkl", current)

    parsed = []

    def _fake_parse(row, cache_dir=None):
        parsed.append(row.name)
        return _Current(bmrb_parser_version())

    monkeypatch.setattr(pipeline, "parse_bmrb_file", _fake_parse)
    monkeypatch.setattr(pd.DataFrame, "parallel_apply", _serial_apply, raising=False)

    entries, failed = pipeline.load_bmrb_entries(bmrb_files, cache_dir=cache)
    assert parsed == ["1"]
    assert failed == {}
    assert sorted(entries.index) == ["1", "2"]


def test_load_bmrb_entries_names_each_failure_and_its_reason(tmp_path, monkeypatch):
    bmrb_files = {i: tmp_path / f"bmr{i}_3.str" for i in ("10", "11", "12", "13")}
    reasons = {
        "10": "ValueError: no chemical shift data in 10",
        "12": "ValueError: no chemical shift data in 12",
        "13": "ValueError: non-unique shift table IDs in 13",
    }

    def _fake_parse(row, cache_dir=None):
        return reasons.get(row.name, _Current(bmrb_parser_version()))

    monkeypatch.setattr(pipeline, "parse_bmrb_file", _fake_parse)
    monkeypatch.setattr(pd.DataFrame, "parallel_apply", _serial_apply, raising=False)

    entries, failed = pipeline.load_bmrb_entries(bmrb_files)
    assert list(entries.index) == ["11"]
    assert failed == reasons
    assert pipeline.failure_report(failed) == [
        "2 x ValueError: no chemical shift data in <id>: 10, 12",
        "1 x ValueError: non-unique shift table IDs in <id>: 13",
    ]


def test_parse_failure_returns_the_reason(tmp_path):
    (tmp_path / "bmr1").mkdir()
    row = pd.Series({"dir": tmp_path / "bmr1"}, name="1")
    reason = pipeline.parse_bmrb_file(row)
    assert isinstance(reason, str) and "file not found" in reason


@requires_bmrb_data
def test_parsed_entry_carries_the_parser_version():
    entry = bmrb.BmrbEntry("34568", paths.RAW_BMRB / "bmr34568")
    assert entry.parser_version == bmrb_parser_version()
    assert entry.source_sha256 == file_sha256(entry.source)
    assert entry.samples["1"].solvent_system == "trifluoroethanol/water"


@requires_bmrb_data
def test_parse_bmrb_file_rewrites_the_pickle_with_the_version(tmp_path):
    cache_fp = tmp_path / "34568.pkl"
    _pickle(cache_fp, _Stale())
    row = pd.Series(
        {"dir": paths.RAW_BMRB / "bmr34568", "cache_fp": cache_fp}, name="34568"
    )
    pipeline.parse_bmrb_file(row, cache_dir=tmp_path)
    reloaded = pipeline.load_cached_entry(cache_fp)
    assert reloaded is not None
    assert reloaded.samples["1"].solvent_system == "trifluoroethanol/water"


@pytest.fixture
def parser_copy(tmp_path, monkeypatch):
    """A copy of the package files the version could read, and the version."""
    import trizod.provenance as provenance

    root = tmp_path / "trizod"
    for rel in ("bmrb/bmrb.py", "constants.py", "scoring/scoring.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(provenance._PKG_ROOT / rel, root / rel)
    monkeypatch.setattr(provenance, "_PKG_ROOT", root)

    def version():
        provenance.bmrb_parser_version.cache_clear()
        return provenance.bmrb_parser_version()

    yield root, version
    provenance.bmrb_parser_version.cache_clear()


@pytest.mark.parametrize("rel", ["bmrb/bmrb.py", "constants.py"])
def test_version_tracks_the_parse_time_files(parser_copy, rel):
    # constants.AA3TO1 decides Entity.seq at parse time (comp_index_sequence),
    # so an edit to it must re-parse the pickled entries like a parser edit
    root, version = parser_copy
    before = version()
    with (root / rel).open("a") as fh:
        fh.write("\n# other parsing code\n")
    assert version() != before


def test_version_ignores_the_scoring_code(parser_copy):
    root, version = parser_copy
    before = version()
    (root / "scoring" / "scoring.py").write_text("# other scoring code\n")
    assert version() == before


def test_parser_and_scoring_versions_differ():
    import trizod.provenance as provenance

    assert bmrb_parser_version() != provenance.scoring_cache_version()


def test_scored_shift_cache_is_keyed_by_the_parser_too(tmp_path, monkeypatch):
    # The wSCS cache is keyed by IDs, not by the conditions the parser read, so
    # a parser change (pH* read as pH, a new unit) must miss it: the scores
    # depend on the parsed conditions and shifts, not only on the scoring code.
    def key():
        return pipeline.wscs_cache_path(tmp_path, "4205", "1", "1", "1", "both")

    before = key()
    monkeypatch.setattr(pipeline, "bmrb_parser_version", lambda: "otherparser")
    assert key() != before
    monkeypatch.setattr(pipeline, "scoring_cache_version", lambda: "otherscoring")
    assert key().parent == tmp_path / "wSCS"
