"""Provenance helpers: code versions for the caches, and the git revision.

* ``scoring_cache_version()`` — a short digest of every source and data file
  of the modules that produce cached scoring artifacts (LACS, scoring, POTENCI
  with its coefficient tables, the shared constants). It is part of the
  ``tmp/wSCS/`` cache key, so that any change to the scoring math invalidates
  stale cache entries by construction, rather than relying on a human to
  remember to bump a version. Over-invalidation (e.g. a comment-only edit
  busting the cache) is deliberately preferred over under-invalidation: the
  cache is a speed optimisation, but silently reusing offsets computed by
  different code is a correctness bug (see issue #20).

* ``potenci_cache_version()`` — the same for POTENCI alone, part of the
  ``tmp/potenci/`` key (``trizod.cache``).

* ``bmrb_parser_version()`` — the same idea for the ``tmp/bmrb_entries/``
  pickle cache: a digest of the parse-time source (the parser and the
  constants it reads), stamped on every parsed ``BmrbEntry`` so a pickle from
  older parsing code is re-parsed instead of reused without the fields the
  parser has since learned.

* ``git_revision()`` — the current commit, stamped into release/manifest
  metadata so a ``scores.json`` can always be traced back to the code that
  produced it.
"""

import hashlib
import os
import subprocess
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

# Subpackages + modules whose contents determine the numeric content of cached
# scoring artifacts. Whole directories are hashed, code and data alike (the
# POTENCI coefficients are CSV files), not a filename allowlist, so that adding
# or splitting a file inside them still moves the version — under-invalidation
# would silently reuse offsets from different code, the very bug this guards
# against, whereas over-invalidation only costs a recompute.
_MATH_DIRS = ("lacs", "scoring", "potenci")
_MATH_FILES = ("constants.py",)

_PKG_ROOT = Path(__file__).resolve().parent


def file_sha256(path: str | os.PathLike) -> str:
    """SHA-256 of a file, read in 1 MiB blocks (release and source manifests).

    Deliberately not cached: a file rewritten at the same path within one
    process must hash anew (release audit 2026-11-17, housekeeping)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hashed_files(directory: Path) -> list[Path]:
    """Every file under ``directory`` that can change a computed value: not
    bytecode, not documentation, not hidden files."""
    return [
        p
        for p in directory.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix not in (".pyc", ".md")
        and not p.name.startswith(".")
    ]


def _digest(paths: Iterable[Path]) -> str:
    """Short digest of the names (relative to the package) and contents of
    ``paths``; ``"nover"`` if one cannot be read (e.g. a zipped install), as a
    stable-but-uninformative tag is safer than crashing the pipeline over a
    cache-key optimisation."""
    h = hashlib.sha256()
    try:
        for p in sorted(paths):
            h.update(str(p.relative_to(_PKG_ROOT)).encode())
            h.update(p.read_bytes())
    except OSError:
        return "nover"
    return h.hexdigest()[:12]


@lru_cache(maxsize=1)
def scoring_cache_version() -> str:
    """Return a short hash of the scoring-math source and data.

    Changes whenever any file under the scoring subpackages (``.py`` and the
    POTENCI ``.csv`` tables alike) or the shared constants changes, so it can be
    embedded in a cache key to force recomputation after a math change.
    """
    paths = [p for d in _MATH_DIRS for p in hashed_files(_PKG_ROOT / d)]
    paths += [_PKG_ROOT / f for f in _MATH_FILES]
    return _digest(paths)


@lru_cache(maxsize=1)
def potenci_cache_version() -> str:
    """Return a short hash of the POTENCI code and coefficient tables.

    Part of the ``tmp/potenci/`` key: a prediction cached by other POTENCI code
    or tables is a miss. (The ``tmp/wSCS/`` key covers POTENCI too, through
    :func:`scoring_cache_version`, but a missed wSCS entry reloads its
    prediction from ``tmp/potenci/``.)
    """
    return _digest(hashed_files(_PKG_ROOT / "potenci"))


#: The files that decide what is pickled into ``tmp/bmrb_entries/``: the parser
#: module, and the constants it reads at parse time (``AA3TO1``, which builds
#: ``Entity.seq`` from the comp index).
_PARSER_FILES = ("bmrb/bmrb.py", "constants.py")


@lru_cache(maxsize=1)
def bmrb_parser_version() -> str:
    """Return a short hash of the parse-time source (``trizod/bmrb/bmrb.py`` and
    ``trizod/constants.py``).

    ``BmrbEntry`` stamps it on every parsed entry, and the pickle cache treats an
    entry carrying any other stamp as a miss. The pickle holds the parsed
    *object*, not the file, so a field the parser learns later (e.g.
    ``_Sample.Solvent_system``) is simply absent from every older pickle -- a
    re-filter on the warm cache would otherwise crash on it, or with a default,
    filter as if nobody had declared it. Same trade-off as
    ``scoring_cache_version``: a comment-only edit costs one re-parse, which is
    cheap next to silently filtering on stale objects. Also part of the
    ``tmp/wSCS/`` key (``pipeline.wscs_cache_path``): the scoring math does not
    depend on the parser, but its inputs do -- the conditions and shifts read
    from the entry.
    """
    return _digest([_PKG_ROOT / f for f in _PARSER_FILES])


@lru_cache(maxsize=1)
def git_revision() -> str:
    """Return the short git commit hash of the working tree, or ``"unknown"``.

    ``"unknown"`` also when the enclosing repository does not track this file:
    an installed copy inside another project's checkout must not be labelled
    with that project's commit. Appends ``"-dirty"`` when the working tree has
    uncommitted changes or the package holds untracked files, so a build from
    modified sources is never silently labelled as a clean commit.
    """
    try:
        subprocess.check_output(
            ["git", "ls-files", "--error-unmatch", Path(__file__).name],
            cwd=_PKG_ROOT,
            stderr=subprocess.DEVNULL,
        )
        sha = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=_PKG_ROOT,
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except (subprocess.SubprocessError, OSError):
        return "unknown"
    try:
        dirty = subprocess.call(
            ["git", "diff", "--quiet", "HEAD"],
            cwd=_PKG_ROOT,
            stderr=subprocess.DEVNULL,
        ) or subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard"],
            cwd=_PKG_ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.SubprocessError, OSError):
        dirty = 0
    return f"{sha}-dirty" if dirty else sha


def pipeline_version() -> str:
    """Full ``pipeline_version`` label stamped into scored/release metadata.

    Owns the ``trizod-<revision>`` format in one place so the two stamp sites
    (scoring output and the release manifest) cannot drift.
    """
    return f"trizod-{git_revision()}"
