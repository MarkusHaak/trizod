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
