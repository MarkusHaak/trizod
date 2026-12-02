"""The SCORED_BY.json stamp covers every file that decides a score."""

import json
import shutil
from pathlib import Path

import pytest

import trizod
from trizod import provenance
from trizod.dataset import scored
from trizod.dataset.tiers import TIER_ORDER

_PKG = Path(trizod.__file__).resolve().parent


def _scored_dir(root):
    for tier in TIER_ORDER:
        (root / tier).mkdir(parents=True)
        (root / tier / "scores.json").write_text('{"ID": "1_1_1_1"}\n')
    return root


@pytest.fixture
def package_copy(tmp_path, monkeypatch):
    """A copy of the package that both the stamp and the cache versions read."""
    copy = tmp_path / "pkg" / "trizod"
    shutil.copytree(_PKG, copy, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setattr(scored, "_PKG", copy)
    monkeypatch.setattr(provenance, "_PKG_ROOT", copy)
    provenance.scoring_cache_version.cache_clear()
    yield copy
    provenance.scoring_cache_version.cache_clear()


def test_the_potenci_tables_are_scoring_code():
    files = {p.relative_to(_PKG).as_posix() for p in scored.scoring_code_files()}
    tables = {
        p.relative_to(_PKG).as_posix() for p in (_PKG / "potenci" / "data").glob("*")
    }
    assert tables and tables <= files
    assert "potenci/README.md" not in files


def test_a_changed_potenci_table_refuses_the_scores(package_copy, tmp_path):
    sd = _scored_dir(tmp_path / "scored")
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "BMRB_SNAPSHOT.json").write_text(
        json.dumps({"n_entries": 1, "entry_list_sha256": "x"})
    )
    scored.write_stamp(sd, snap)
    assert scored.problems(sd, snap) == []

    table = package_copy / "potenci" / "data" / "centshifts.csv"
    table.write_text(table.read_text().replace("0", "1", 1))
    provenance.scoring_cache_version.cache_clear()

    assert any("scoring code differs" in p for p in scored.problems(sd, snap))


def test_a_stamp_of_another_scoring_cache_version_is_refused(tmp_path, monkeypatch):
    sd = _scored_dir(tmp_path / "scored")
    scored.write_stamp(sd, tmp_path)
    monkeypatch.setattr(scored, "scoring_cache_version", lambda: "other")
    assert any("scoring code differs" in p for p in scored.problems(sd))
