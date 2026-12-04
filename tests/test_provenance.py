"""Provenance + determinism regression (issue #20).

Covers the two defensive guarantees added after issue #20:

* the scoring-code version is stable within a build and embeddable in the
  wSCS cache key, so a math change cannot be silently masked by a stale cache;
  it covers the POTENCI coefficient tables as well as the code, and so does the
  key of the POTENCI cache;
* the LACS offset computation is bit-reproducible for identical input, i.e.
  the reported "non-determinism" is not intrinsic to the algorithm.
"""

import hashlib
import re
import shutil

import numpy as np
import pytest

import trizod.provenance as provenance
from trizod.lacs import compute_lacs_offsets
from trizod.provenance import git_revision, scoring_cache_version

from .test_lacs import _SEQ, _SEQ_NUMS, _generate_shifts


def test_scoring_cache_version_is_stable_hex():
    v = scoring_cache_version()
    assert isinstance(v, str)
    # 12-char hex digest, or the documented "nover" fallback.
    assert v == "nover" or re.fullmatch(r"[0-9a-f]{12}", v)
    # Deterministic within a process (also exercises the lru_cache).
    assert scoring_cache_version() == v


def test_git_revision_is_nonempty_string():
    rev = git_revision()
    assert isinstance(rev, str) and rev


def test_lacs_offsets_bit_reproducible():
    """Same input -> byte-identical offsets across many repeats.

    Issue #20 hypothesised BLAS-threading non-determinism inside the LACS
    robust fit. This asserts the offsets are exactly reproducible so any real
    future regression (an unseeded RNG, an order-dependent reduction) is caught.
    """
    seq, seq_nums = _SEQ, _SEQ_NUMS
    obs = _generate_shifts(seq, secondary_noise_std=1.0, rng=np.random.default_rng(0))
    first = compute_lacs_offsets(seq, seq_nums, obs)
    for _ in range(25):
        again = compute_lacs_offsets(seq, seq_nums, obs)
        assert again.keys() == first.keys()
        for atom, val in first.items():
            assert again[atom] == val, f"{atom} offset not reproducible"


@pytest.fixture
def package_copy(tmp_path, monkeypatch):
    """A copy of the hashed package files, which the version functions read."""
    root = tmp_path / "trizod"
    for name in (*provenance._MATH_DIRS, *provenance._MATH_FILES):
        src = provenance._PKG_ROOT / name
        if src.is_dir():
            shutil.copytree(
                src, root / name, ignore=shutil.ignore_patterns("__pycache__")
            )
        else:
            shutil.copy(src, root / name)
    monkeypatch.setattr(provenance, "_PKG_ROOT", root)

    def versions():
        provenance.scoring_cache_version.cache_clear()
        provenance.potenci_cache_version.cache_clear()
        return provenance.scoring_cache_version(), provenance.potenci_cache_version()

    yield root, versions
    provenance.scoring_cache_version.cache_clear()
    provenance.potenci_cache_version.cache_clear()


def test_a_potenci_table_is_part_of_both_versions(package_copy):
    """The POTENCI coefficients live in CSV files, not in the code."""
    root, versions = package_copy
    before = versions()
    table = root / "potenci" / "data" / "centshifts.csv"
    table.write_text(table.read_text().replace("177.", "277.", 1))
    after = versions()
    assert after[0] != before[0] and after[1] != before[1]


def test_potenci_version_ignores_the_other_scoring_code(package_copy):
    root, versions = package_copy
    before = versions()
    (root / "scoring" / "scoring.py").write_text("# other scoring code\n")
    after = versions()
    assert after[0] != before[0]
    assert after[1] == before[1]


def test_documentation_is_not_hashed(package_copy):
    root, versions = package_copy
    before = versions()
    (root / "potenci" / "README.md").write_text("other words")
    assert versions() == before


def test_potenci_cache_key_carries_the_potenci_version(monkeypatch):
    import trizod.cache as cache

    key = cache._potenci_cache_key("ACDEFG", 298.0, 7.0, 0.1)
    monkeypatch.setattr(cache, "potenci_cache_version", lambda: "otherpotenci")
    assert cache._potenci_cache_key("ACDEFG", 298.0, 7.0, 0.1) != key


def test_file_sha256_rehashes_a_file_rewritten_in_place(tmp_path):
    """Release audit (housekeeping): ``file_sha256`` was ``lru_cache``-d on the
    path, so a file rewritten at the same path inside one process returned its
    old hash -- and the release MANIFEST is built from these hashes."""
    from trizod.provenance import file_sha256

    path = tmp_path / "f.txt"
    path.write_text("one")
    first = file_sha256(path)
    path.write_text("two")
    assert file_sha256(path) != first
    assert file_sha256(path) == hashlib.sha256(b"two").hexdigest()
