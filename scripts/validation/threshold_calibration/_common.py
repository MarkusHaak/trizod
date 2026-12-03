"""Shared by the threshold-calibration scripts (xray/, hetnoe/, framework/): the data
root, the label build and an optional file digest."""

from __future__ import annotations

import os
from pathlib import Path

from trizod.paths import DATA_ROOT_ENV
from trizod.provenance import file_sha256

#: The release Parquet the labels are made on (the label build), under the data root.
#: framework/compute.py re-joins the labels to the build it calibrates, by chain id
#: and sequence.
LABEL_RELEASE = Path("data/interim/rebuild-2026-11-11/release/trizod_dataset.parquet")


def data_root() -> Path:
    """$TRIZOD_DATA_ROOT (as in trizod.paths; $TRIZOD_ROOT is read too), else the
    first ancestor of this file that holds data/interim (worktrees live inside the
    main checkout, which holds the data), else the code checkout."""
    for name in (DATA_ROOT_ENV, "TRIZOD_ROOT"):
        env = os.environ.get(name)
        if env:
            return Path(env).expanduser()
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "data" / "interim").is_dir():
            return p
    return here.parents[3]


def label_release() -> Path:
    """$TRIZOD_RELEASE_PARQUET, else :data:`LABEL_RELEASE` under the data root."""
    env = os.environ.get("TRIZOD_RELEASE_PARQUET")
    return Path(env).expanduser() if env else data_root() / LABEL_RELEASE


def optional_sha256(path) -> str | None:
    """SHA-256 of ``path``, None when it is not a file."""
    return file_sha256(path) if Path(path).is_file() else None
