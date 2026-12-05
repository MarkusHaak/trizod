"""Build selection, G-score cuts, split values and input-keyed caches, shared by the paper
figures and ``make_numbers``.

One place decides which build the paper describes and where the G-score cuts lie, so the
artwork (``style_paper``) and the prose (``scripts/manuscript/make_numbers.py``,
``threshold_numbers.py``) can never read two builds or two cuts. This module imports neither
matplotlib nor pyarrow.

**G-score cuts** (:data:`G_ORD`, :data:`G_DIS`, :data:`G_CONF`). The three calibrated cuts
are defined here and nowhere else; ``style_paper`` re-exports them and both numbers scripts
import them. Convention: a residue is disordered at G >= t, never G > t.

**Split values** (:data:`TEST_SPLITS`): the release Parquet's ``split`` column.

**Build selection** (:func:`resolve`). The default is the build of record, the build behind
the published dataset v0.4.3 (bundle ``trizod-af777c4`` of ``data/interim/rebuild-2026-12-03b/``,
release Parquets of ``data/release/trizod-dataset-v0.4.3/``) in the checkout that holds
``data/`` (a git worktree uses the main checkout's). It is the same build that
``env_2026-12-03b.sh`` selects. A default build whose dataset version is not
``release_info.DATASET_VERSION`` stops the generators (:func:`require_current`), so a new
dataset version needs a new build of record here or the variables below. ``make_numbers``
has no default build: it stops unless the four build variables and the data root
(``TRIZOD_DATA_ROOT`` or ``--root``) are set. Environment
variables override each path (``README.md``, "Selecting the build"):

=====================  ===================================================  ==============================
variable               what                                                 default
=====================  ===================================================  ==============================
``TRIZOD_DATA_ROOT``   root with ``data/raw``, ``data/external``, ``tmp/``  ``<record>/root``
``TRIZOD_BUILD_DIR``   ``final_dataset/``, ``testset/``, ``mmseqs/``        ``<root>/data/interim/build``
``TRIZOD_RELEASE_DIR`` ``trizod_dataset.parquet``, ``trizod_shifts.parquet``  ``data/release/trizod-dataset-v0.4.3``
``TRIZOD_BUNDLE``      release bundle (``MANIFEST.json``, ``scores/`` ...)  ``<build>/release_bundle/trizod-dataset-0.4.3``
``TRIZOD_REBUILD_LOG`` the build log (``print_filter_losses()`` reports)    ``<record>/build.log``
``TRIZOD_PKL_DIR``     the build's BmrbEntry pickles                        ``<root>/tmp/bmrb_entries``
``TRIZOD_DRAW_DIR``    the 2026-08-11 test-set draw (``_tmp/``)             ``<build>/testset`` if it holds ``_tmp/``, else ``<checkout>/data/interim/build/testset``
``TRIZOD_CHEZOD_VER``  the CheZOD reproduction run (LACS off)               the record's run of 2026-12-03 (other roots: ``<root>/data/interim/chezod_verification``)
``TRIZOD_CACHE_DIR``   the generators' caches                               ``tmp/`` of the code checkout
``TRIZOD_MMSEQS``      the MMseqs2 binary (:func:`mmseqs_exe`)              ``tools/mmseqs-18-8cc5c`` of the root or the checkout, else PATH
=====================  ===================================================  ==============================

The four build variables (build, release, bundle, log) go together: setting some of them
but not all raises, and the generators and ``make_numbers`` stop when another data root is
set without them (:func:`require_one_build`), so a partial override never mixes two builds.
``TRIZOD_CHEZOD_VER``
names the folder of one CheZOD1325 reproduction run (``trizod_potenci_only.json``,
``reproduce_summary.json``, ``summary.json``, ``per_entry.csv``; written by
``scripts/validation/reproduce_chezod.py`` and ``verify_chezod_parsing.py``); the
figures and ``make_numbers`` read that folder only through :attr:`Build.chezod_ver`.

**Input-keyed caches** (:func:`keyed_json`). A cache is valid only for the inputs it was
computed from. Its key is a digest of everything that decides the result, typically
:func:`snapshot_digest` (the raw BMRB snapshot), :func:`build_digest` (the build's
``MANIFEST.json``), :func:`code_digest` (the code that computes it) and the command or
arguments. A cache written for other inputs is recomputed, never silently reused.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trizod import paths
from trizod.dataset.mmseqs import (
    RELEASE_MMSEQS,
    RELEASE_TAG,
    mmseqs_build,
    mmseqs_version,
)
from trizod.io.atomic import atomic_write
from trizod.provenance import file_sha256

REPO = paths.ROOT  # the code checkout: scripts/, docs/, trizod/


def checkout_label(p: Path | str, repo: Path = REPO) -> str:
    """``p`` relative to the code checkout, else to the main checkout around a nested
    worktree (``data/`` lives there). For labels in files that leave this machine: they
    must not name a home folder. A path outside both stays as it is."""
    p = Path(p)
    main = next((d for d in repo.parents if (d / ".git").is_dir()), None)
    for base in (repo, main):
        if base is not None and p.is_relative_to(base):
            return str(p.relative_to(base))
    return str(p)


# ----------------------------------------------------------------------------------
# G-score cuts: the calibrated three-cut scheme, set HERE ONLY
# ----------------------------------------------------------------------------------
# The cuts of the threshold framework (publication notes, manuscript-revision-2026-11,
# "Threshold framework soundness check", section 1; scripts/validation/threshold_calibration/
# framework): the smallest G at which the posterior probability of disorder reaches 0.10 /
# 0.50 / 0.90 at the reference-consensus prevalence of the strict tier's unbound chains,
# reported as multiples of 0.05 under the dated rule "keep each value while it lies inside the
# 95 % interval of its strict-tier estimate, else take the nearest multiple of 0.05 inside the
# interval". The recalibration on the rebuilt strict tier may still move a value: change it
# here, and the figures (style_paper), numbers.tex (make_numbers) and numbers_threshold.tex
# (threshold_numbers, which checks the framework's paper values against these) follow.
# Convention (checklist F32): disordered at G >= t; ordered at G < t.
G_ORD = 0.15  # ordered edge: a residue with G < G_ORD is (confidently) ordered
G_DIS = 0.35  # the binary cut: a residue with G >= G_DIS is disordered
G_CONF = 0.70  # disordered edge: a residue with G >= G_CONF is confidently disordered
# Zones of the paper: ordered G < G_ORD; ambiguous G_ORD <= G < G_DIS; disordered G >= G_DIS
# (the binary call), of which confidently disordered G >= G_CONF. Supplementary Fig. S20 and
# threshold_numbers call G_ORD <= G < G_CONF the indeterminate zone.

# ----------------------------------------------------------------------------------
# split values of the release Parquet (scripts/build_parquet_dataset.py)
# ----------------------------------------------------------------------------------
# train / redundant / excluded / test_trizod / test_chezod117
TEST_SPLITS = ("test_trizod", "test_chezod117")  # the two test sets: never training

# ----------------------------------------------------------------------------------
# build of record: dataset v0.4.3 (published 3 Dec 2026), as env_2026-12-03b.sh selects it
# ----------------------------------------------------------------------------------
BUILD_OF_RECORD = "trizod-af777c4"  # pipeline_version of the bundle behind v0.4.3
# its dataset_version (release_info.DATASET_VERSION when built)
RECORD_VERSION = "0.4.3"
# the date tag of the build and of the analysis runs made on it (paper_inputs.sh): one edit
# moves every RECORD_* folder below to the next build
RECORD_TAG = "2026-12-03b"
# <checkout>/data/interim/<RECORD_NAME>: root/, log
RECORD_NAME = f"rebuild-{RECORD_TAG}"
RECORD_BUNDLE = f"trizod-dataset-{RECORD_VERSION}"  # build_dataset.sh names it so
RECORD_LOG = "build.log"
# below <checkout>/data: the published Parquet pair, the CheZOD1325 reproduction run (LACS
# off, release code), the threshold framework run of the release, the re-referencing
# ablation (scripts/validation/rereferencing_ablation.py, Supplementary Fig. 6d) and the
# rBMRB comparison (scripts/rbmrb/, numbers_rbmrb.tex) of its code
RECORD_RELEASE = Path("release") / f"trizod-dataset-v{RECORD_VERSION}"
RECORD_CHEZOD = (
    Path("interim") / f"chezod_verification_{RECORD_TAG}" / "snapshot_2026-11-11"
)
RECORD_FRAMEWORK = Path("interim") / RECORD_NAME / "calibration"
RECORD_ABLATION = Path("interim") / f"rereferencing-ablation-{RECORD_TAG}"
RECORD_RBMRB = Path("interim") / f"rbmrb-compare-{RECORD_TAG}"
BUILD_VARS = (
    "TRIZOD_BUILD_DIR",
    "TRIZOD_RELEASE_DIR",
    "TRIZOD_BUNDLE",
    "TRIZOD_REBUILD_LOG",
)


def find_checkout(start: Path = REPO) -> Path:
    """The first of ``start`` and its parents that holds ``data/interim/build`` (the main
    checkout; a git worktree has no ``data/`` of its own), else ``start``."""
    for p in [start, *start.parents]:
        if (p / "data" / "interim" / "build").is_dir():
            return p
    return start


CHECKOUT = find_checkout()
RECORD_DIR = CHECKOUT / "data" / "interim" / RECORD_NAME


def env_path(name: str, default: Path) -> Path:
    """``$name`` as an absolute path when set and non-empty, else ``default``."""
    v = os.environ.get(name)
    return Path(v).expanduser().resolve() if v else default


def cache_root() -> Path:
    """``$TRIZOD_CACHE_DIR``, else ``tmp/`` of the code checkout."""
    return env_path("TRIZOD_CACHE_DIR", paths.TMP)


@dataclass(frozen=True)
class Build:
    """Input locations of one build (see the module docstring)."""

    root: Path  # data root: data/raw, data/external, tmp/
    build: Path  # final_dataset/, testset/, mmseqs/
    release: Path  # trizod_dataset.parquet, trizod_shifts.parquet (+ post-build files)
    bundle: Path  # MANIFEST.json, scores/, train/, test/
    log: Path  # build log
    pkl: Path  # BmrbEntry pickle cache of the build
    draw: Path  # the 2026-08-11 test-set draw (_tmp/, TriZOD_test_set_clu.tsv)
    # the CheZOD1325 reproduction run (LACS off): trizod_potenci_only.json,
    # reproduce_summary.json, summary.json, per_entry.csv
    chezod_ver: Path

    @property
    def pq_main(self) -> Path:
        """The release Parquet, one row per chain."""
        return self.release / "trizod_dataset.parquet"

    @property
    def pq_shifts(self) -> Path:
        """The release shift Parquet, one row per deposited shift."""
        return self.release / "trizod_shifts.parquet"

    @property
    def manifest(self) -> Path:
        """The bundle's ``MANIFEST.json``."""
        return self.bundle / "MANIFEST.json"

    @property
    def layout(self):
        """:func:`trizod.paths.layout` of the data root (raw, external, interim paths)."""
        return paths.layout(self.root)


def resolve(root: Path | None = None) -> Build:
    """The build to read: the build of record unless environment variables say otherwise.

    ``root`` (``make_numbers --root``) wins over ``$TRIZOD_DATA_ROOT``."""
    set_vars = [v for v in BUILD_VARS if os.environ.get(v)]
    if set_vars and len(set_vars) != len(BUILD_VARS):
        missing = ", ".join(v for v in BUILD_VARS if v not in set_vars)
        raise SystemExit(
            f"{', '.join(set_vars)} set but not {missing}: set all four build variables "
            "(scripts/figures/paper/README.md, 'Selecting the build') or none for the "
            f"build of record ({RECORD_DIR})"
        )
    record_root = RECORD_DIR / "root"
    if root is None:
        root = env_path(
            "TRIZOD_DATA_ROOT", record_root if record_root.is_dir() else CHECKOUT
        )
    root = Path(root).expanduser().resolve()
    L = paths.layout(root)
    build = env_path("TRIZOD_BUILD_DIR", L.interim_build)
    testset = build / "testset"
    on_record = root == record_root.resolve()
    return Build(
        root=root,
        build=build,
        release=env_path("TRIZOD_RELEASE_DIR", CHECKOUT / "data" / RECORD_RELEASE),
        bundle=env_path("TRIZOD_BUNDLE", build / "release_bundle" / RECORD_BUNDLE),
        log=env_path("TRIZOD_REBUILD_LOG", RECORD_DIR / RECORD_LOG),
        pkl=env_path("TRIZOD_PKL_DIR", L.pkl_dir),
        draw=env_path(
            "TRIZOD_DRAW_DIR", _draw_dir(testset, L.interim_build / "testset")
        ),
        chezod_ver=env_path(
            "TRIZOD_CHEZOD_VER",
            CHECKOUT / "data" / RECORD_CHEZOD
            if on_record
            else L.interim_chezod_verification,
        ),
    )


def is_default(b: Build) -> bool:
    """True when ``b`` is the build of record (no build variable set, the record's root)."""
    return b.root == (RECORD_DIR / "root").resolve() and not any(
        os.environ.get(v) for v in BUILD_VARS
    )


def require_one_build(b: Build) -> None:
    """Fail when ``b`` has another data root than the build of record but its release and
    log (the build and the bundle follow the root, the release and the log do not)."""
    if b.root != (RECORD_DIR / "root").resolve() and not any(
        os.environ.get(v) for v in BUILD_VARS
    ):
        raise SystemExit(
            f"data root {b.root} is not the build of record's ({RECORD_DIR / 'root'}): set "
            f"{', '.join(BUILD_VARS)} too (scripts/figures/paper/README.md, 'Selecting the "
            "build')"
        )


def current_version() -> str:
    """The dataset version the code describes (``release_info.DATASET_VERSION``)."""
    from trizod.dataset.release_info import DATASET_VERSION

    return DATASET_VERSION


def require_current(b: Build, release_version: str | None) -> None:
    """Stop when the build of record is not the current dataset version.

    ``release_version`` is the ``dataset_version`` of the build's Parquet (None when it
    records none). The default build must be the current version, so a run without the
    ``TRIZOD_*`` variables never describes an older release under the current version
    number. A build selected by the variables may be an older one (to redraw a published
    figure, say); it gets a note on stderr."""
    want = current_version()
    if release_version == want:
        return
    msg = (
        f"the build's Parquet ({b.pq_main}) is dataset version {release_version}, the "
        f"code describes {want}"
    )
    if is_default(b):
        raise SystemExit(
            f"{msg}: the build of record (paper_config.RECORD_*) is stale. Point it at "
            "the build of the current version, or select a build with the TRIZOD_* "
            "variables (scripts/figures/paper/README.md, 'Selecting the build')"
        )
    print(f"NOTE: {msg}", file=sys.stderr)


def framework_dir() -> Path:
    """The threshold framework run (``$TRIZOD_THRESHOLD_FRAMEWORK_DIR``): the record's run
    for the build of record; a build selected by the variables must name its own."""
    v = os.environ.get("TRIZOD_THRESHOLD_FRAMEWORK_DIR")
    if v:
        return Path(v).expanduser().resolve()
    if any(os.environ.get(x) for x in BUILD_VARS):
        raise SystemExit(
            "TRIZOD_* build variables set but not TRIZOD_THRESHOLD_FRAMEWORK_DIR: name "
            "the threshold framework run of that build"
        )
    return CHECKOUT / "data" / RECORD_FRAMEWORK


def _draw_dir(*candidates: Path) -> Path:
    """The first test-set directory that holds the 2026-08-11 draw (``_tmp/``): the build's,
    then the data root's, else the checkout's (where the draw was made)."""
    for d in candidates:
        if (d / "_tmp").is_dir():
            return d
    return CHECKOUT / "data" / "interim" / "build" / "testset"


def read_manifest(b: Build) -> dict:
    """The bundle's ``MANIFEST.json`` (``{}`` when it cannot be read)."""
    try:
        return json.loads(b.manifest.read_text())
    except (OSError, ValueError):
        return {}


def filter_defaults(columns: list[str]) -> dict[str, dict[str, Any]]:
    """``{tier: {column: value}}`` of ``trizod.trizod.filter_defaults`` (a range or a
    token list as a list, an open bound as an infinite float), read in a child process:
    importing ``trizod.trizod`` loads the scoring pipeline."""
    code = (
        "import json, sys; from trizod.trizod import filter_defaults as f; "
        "print(json.dumps(f[sys.argv[1:]].to_dict('index')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, *columns],
        capture_output=True,
        text=True,
        cwd=REPO,
        check=False,  # the return code is checked below, with the child's stderr
    )
    if out.returncode != 0:
        raise SystemExit(f"could not read filter_defaults: {out.stderr[-500:]}")
    return json.loads(out.stdout)


# ----------------------------------------------------------------------------------
# input digests and keyed caches
# ----------------------------------------------------------------------------------
def _sha(data: bytes) -> str:
    """Hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


_DIGESTS: dict = {}  # per-process memo of the digests below, keyed by kind and path


def snapshot_digest(raw_dir: Path) -> str:
    """Digest of the raw BMRB snapshot: its ``BMRB_SNAPSHOT.json`` (retrieval record and
    entry list), else the sorted entry-directory listing."""
    raw_dir = Path(raw_dir)
    k = ("snapshot", str(raw_dir))
    if k not in _DIGESTS:
        rec = raw_dir / "BMRB_SNAPSHOT.json"
        if rec.is_file():
            _DIGESTS[k] = file_sha256(rec)
        else:
            names = sorted(os.listdir(raw_dir)) if raw_dir.is_dir() else []
            _DIGESTS[k] = _sha("\n".join(names).encode())
    return _DIGESTS[k]


def build_digest(b: Build) -> str:
    """Digest of the build: its ``pipeline_version`` plus the bytes of ``MANIFEST.json``
    (which lists the checksums of the release files)."""
    k = ("build", str(b.manifest))
    if k not in _DIGESTS:
        sha = file_sha256(b.manifest) if b.manifest.is_file() else _sha(b"")
        pv = read_manifest(b).get("pipeline_version")
        _DIGESTS[k] = f"{pv}:{sha}"
    return _DIGESTS[k]


def release_digest(b: Build) -> str:
    """Digest of the release Parquet pair. A release can change under one bundle (v0.4.2
    reuses the v0.4.1 bundle), so a cache computed from the Parquets keys on this, not only
    on :func:`build_digest`."""
    k = ("release", str(b.pq_main), str(b.pq_shifts))
    if k not in _DIGESTS:
        _DIGESTS[k] = _sha(
            "".join(
                file_sha256(p) if p.is_file() else "missing"
                for p in (b.pq_main, b.pq_shifts)
            ).encode()
        )
    return _DIGESTS[k]


def code_digest(*objs) -> str:
    """Digest of the source of functions/classes/modules (``repr`` for other objects), so a
    change in the code that computes a cache invalidates it (no hand-bumped versions).

    Only the source text of the objects passed is hashed: the module constants
    and helper functions they read are outside the key unless passed as well.
    Any edit inside a digested function, a comment included, misses the cache."""
    h = hashlib.sha256()
    for o in objs:
        try:
            s = inspect.getsource(o)
        except (TypeError, OSError):
            s = repr(o)
        h.update(s.encode())
        h.update(b"\0")
    return h.hexdigest()


def input_key(inputs: dict) -> str:
    """Short digest of ``inputs`` (any JSON-serialisable mapping; paths become strings)."""
    return _sha(json.dumps(inputs, sort_keys=True, default=str).encode())[:16]


def read_keyed(path: Path, inputs: dict):
    """The data cached at ``path`` when it was written for exactly ``inputs``, else None."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
    except ValueError:  # a cache another process is still writing
        return None
    if not isinstance(d, dict) or d.get("_key") != input_key(inputs):
        return None
    return d.get("data")


def write_keyed(path: Path, inputs: dict, data) -> None:
    """Write ``data`` to ``path`` with the key of ``inputs`` (atomic: a concurrent reader
    never sees half a file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_write(path, "w") as fh:
        json.dump(
            {"_key": input_key(inputs), "_inputs": inputs, "data": data},
            fh,
            default=str,
        )


def keyed_json(
    path: Path, inputs: dict, compute: Callable[[], Any], refresh: bool = False
):
    """``compute()``, cached as JSON at ``path`` and reused only for the same ``inputs``.

    ``inputs`` names everything the result depends on (snapshot / build digests, a code
    digest, the command or arguments); the cache file stores them next to the data, so a
    stale cache can be told apart by eye too."""
    if not refresh:
        hit = read_keyed(path, inputs)
        if hit is not None:
            return hit
    t = time.time()
    out = compute()
    write_keyed(path, inputs, out)
    print(f"  computed {Path(path).name} in {time.time() - t:.0f} s", file=sys.stderr)
    return out


# ----------------------------------------------------------------------------------
# MMseqs2: one binary for every generator, the build's
# ----------------------------------------------------------------------------------
MMSEQS_TOOL = f"mmseqs-{RELEASE_TAG}"  # <base>/tools/<MMSEQS_TOOL>/mmseqs/bin/mmseqs


def mmseqs_exe(root: Path | None = None) -> str:
    """The MMseqs2 binary: ``$TRIZOD_MMSEQS``, else ``tools/mmseqs-18-8cc5c`` of the data
    root or of the checkout, else ``mmseqs`` on PATH."""
    v = os.environ.get("TRIZOD_MMSEQS")
    if v:
        return v
    for base in [*([root] if root is not None else []), CHECKOUT, REPO]:
        exe = Path(base) / "tools" / MMSEQS_TOOL / "mmseqs" / "bin" / "mmseqs"
        if exe.exists():
            return str(exe)
    return "mmseqs"


def mmseqs_label(exe: str | None = None) -> str:
    """MMseqs2 label without local paths: ``MMseqs2 18-8cc5c`` for the tools folder, else
    the first 7 characters of ``mmseqs version``."""
    exe = exe or mmseqs_exe()
    for d in Path(exe).parents:
        if d.name.startswith("mmseqs-"):
            return f"MMseqs2 {d.name.removeprefix('mmseqs-')}"
    v = mmseqs_version(exe)
    return f"MMseqs2 {v[:7]}" if v else "MMseqs2 (version unknown)"


def require_mmseqs(expected: str | None = None, exe: str | None = None) -> str:
    """The version of ``exe``; stop unless it is the build of ``expected`` (the version a
    build recorded, e.g. ``MANIFEST.json`` ``leakage.mmseqs_version``; default
    ``trizod.dataset.mmseqs.RELEASE_MMSEQS``). Versions differ on alignments near the
    thresholds, so a figure searched with another one does not show the build's split."""
    expected = expected or RELEASE_MMSEQS
    exe = exe or mmseqs_exe()
    found = mmseqs_version(exe)
    if found is None or mmseqs_build(found) != mmseqs_build(expected):
        raise SystemExit(
            f"MMseqs2 {exe} is {found or 'not runnable'}, the build used {expected}: set "
            f"TRIZOD_MMSEQS or put tools/{MMSEQS_TOOL} in place"
        )
    return found


def build_mmseqs(b: Build, exe: str | None = None) -> tuple[str, str]:
    """``(binary, version)`` of the build's MMseqs2: ``exe`` (default :func:`mmseqs_exe` of
    the build's root), checked against the version the bundle's ``MANIFEST.json`` records
    for the leakage search (:func:`require_mmseqs`)."""
    exe = exe or mmseqs_exe(b.root)
    rec = read_manifest(b).get("leakage", {}).get("mmseqs_version")
    return exe, require_mmseqs(rec, exe)


@contextlib.contextmanager
def mmseqs_on_path(exe: str, version: str):
    """``exe`` first on PATH as ``mmseqs`` while the block runs: ``trizod.dataset.mmseqs``
    runs the ``mmseqs`` it finds on PATH. Stops unless that one prints ``version``."""
    found = shutil.which(exe)
    if found is None:
        raise SystemExit(f"MMseqs2 {exe} not found (set TRIZOD_MMSEQS)")
    old = os.environ.get("PATH", "")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "mmseqs").symlink_to(Path(found).resolve())
        os.environ["PATH"] = f"{d}{os.pathsep}{old}"
        try:
            ran = mmseqs_version()
            if ran != version:
                raise SystemExit(
                    f"mmseqs on PATH is {ran}, not {version} of {exe}: the search would "
                    "run another MMseqs2"
                )
            yield
        finally:
            os.environ["PATH"] = old


def run_mmseqs(args: list, log: Path, exe: str | None = None) -> None:
    """Run ``mmseqs <args>``, appending its output to ``log``."""
    with open(log, "a") as fh:
        subprocess.run(
            [exe or mmseqs_exe(), *map(str, args)],
            check=True,
            stdout=fh,
            stderr=subprocess.STDOUT,
        )
