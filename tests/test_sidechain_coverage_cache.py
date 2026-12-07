"""The counter cache of ``scripts/sidechain_coverage.py`` carries the parser
version, and a cache from other parsing code is refused (bug141)."""

import importlib.util

import numpy as np
import pytest

from trizod import paths

from ._release_fixtures import scored_dir

_spec = importlib.util.spec_from_file_location(
    "sidechain_coverage", paths.ROOT / "scripts" / "sidechain_coverage.py"
)
scc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scc)


def test_cache_from_another_parser_is_refused(tmp_path):
    ids = ["1_1_1_1"]
    scored = scored_dir(tmp_path / "scored", ids)
    cache = tmp_path / "c.npz"
    np.savez_compressed(
        cache,
        ids=np.array(ids),
        source_ids=np.array(ids),
        parser_version=np.array("old"),
        n_sidechain=np.array([0]),
    )
    with pytest.raises(SystemExit, match="pars"):
        scc.main(["--scored-dir", str(scored), "--cache", str(cache)])


def test_a_saved_cache_is_reused_for_the_same_chains(tmp_path):
    cache = tmp_path / "c.npz"
    counters = {"n_sidechain": np.array([3, 0])}
    scc.save_counters(cache, np.array(["1_1_1_1", "2_1_1_1"]), counters, ["2_1_1_1"])
    ids, arrays = scc.load_counters(cache, ["2_1_1_1"])
    assert ids.tolist() == ["1_1_1_1", "2_1_1_1"]
    assert list(arrays) == ["n_sidechain"]
    assert arrays["n_sidechain"].tolist() == [3, 0]


def test_a_cache_of_another_scored_set_is_refused(tmp_path):
    cache = tmp_path / "c.npz"
    scc.save_counters(cache, np.array(["1_1_1_1"]), {}, ["1_1_1_1"])
    with pytest.raises(SystemExit, match="different scored set"):
        scc.load_counters(cache, ["1_1_1_1", "2_1_1_1"])
