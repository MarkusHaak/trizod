"""The counter cache of ``scripts/sidechain_coverage.py`` carries the parser
version, and a cache from other parsing code is refused (bug141)."""

import importlib.util
import json

import numpy as np
import pytest

from trizod import paths

_spec = importlib.util.spec_from_file_location(
    "sidechain_coverage", paths.ROOT / "scripts" / "sidechain_coverage.py"
)
scc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scc)


def _scored(tmp_path, ids):
    for tier in scc.TIERS:
        (tmp_path / "scored" / tier).mkdir(parents=True)
        (tmp_path / "scored" / tier / "scores.json").write_text(
            "".join(json.dumps({"ID": i}) + "\n" for i in ids)
        )
    return tmp_path / "scored"


def test_cache_from_another_parser_is_refused(tmp_path):
    ids = ["1_1_1_1"]
    scored = _scored(tmp_path, ids)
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
