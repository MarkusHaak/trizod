"""The provenance stamp of a set of scored tiers (``<scored>/SCORED_BY.json``).

``trizod score`` writes ``<scored>/<tier>/scores.json`` with no record of the
code or the BMRB snapshot that made it. ``scripts/build_dataset.sh`` writes
this stamp right after scoring; ``trizod dataset package`` copies it into the
bundle MANIFEST (``scoring``), and the release names its scoring commit from it
(:func:`trizod.dataset.release_info.bundle_scoring_version`).

:func:`problems` refuses scores of other code: a stamp whose scoring code
(:func:`scoring_code_sha256`, code and data files such as the POTENCI tables;
or ``scoring_cache_version``) or parser differs from this checkout's, whose
snapshot is not the one given, or whose ``scores.json`` files changed after it;
with ``require_clean`` (``check --require-clean``, a release build) also scores
of uncommitted code. Scores made by an earlier commit with byte-identical
scoring code pass, and the stamp still names that commit.

Usage::

    uv run python -m trizod.dataset.scored write --scored-dir <dir> --bmrb-dir <snapshot>
    uv run python -m trizod.dataset.scored check --scored-dir <dir> --bmrb-dir <snapshot> [--require-clean]
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import trizod
from trizod.dataset import release_info as ri
from trizod.dataset.tiers import TIER_ORDER
from trizod.provenance import (
    bmrb_parser_version,
    file_sha256,
    hashed_files,
    pipeline_version,
    scoring_cache_version,
)

STAMP = "SCORED_BY.json"
_PKG = Path(trizod.__file__).resolve().parent
#: Package folders that do not score: the dataset chain, the figures and the
#: shift-table writer (run when the Parquet is built).
NOT_SCORING = ("dataset", "figures", "shifts")
#: Files outside those folders that do not score: the aligner, the
#: cross-references and the UniProt mapping (run when the Parquet is built),
#: the FASTA helpers and the repository paths.
NOT_SCORING_FILES = (
    "align.py",
    "bmrb/uniprot_map.py",
    "bmrb/uniprot_source.py",
    "bmrb/xref_sources.py",
    "bmrb/xrefs.py",
    "io/fasta.py",
    "paths.py",
)
#: Files of those folders that scoring reads: the withdrawn-entry list (which
#: entries are scored) and the membrane-mimetic overrides (tier membership),
#: with the reader they share.
SCORING_DATASET_FILES = (
    "dataset/curated.py",
    "dataset/withdrawn.py",
    "dataset/data/withdrawn_entries.tsv",
    "dataset/data/membrane_overrides.tsv",
)


def scoring_code_files() -> list[Path]:
    """Every file of this package that decides a score or a tier: the code and
    the data files next to it (the POTENCI coefficient tables)."""
    files = [
        p
        for p in hashed_files(_PKG)
        if p.relative_to(_PKG).parts[0] not in NOT_SCORING
        and p.relative_to(_PKG).as_posix() not in NOT_SCORING_FILES
    ]
    files += [_PKG / f for f in SCORING_DATASET_FILES]
    return sorted(files)


def scoring_code_sha256() -> str:
    """SHA-256 over the paths and bytes of :func:`scoring_code_files`."""
    h = hashlib.sha256()
    for p in scoring_code_files():
        h.update(p.relative_to(_PKG).as_posix().encode() + b"\0")
        h.update(p.read_bytes())
    return h.hexdigest()


def _snapshot(bmrb_dir) -> dict:
    """The snapshot's identity (:func:`~trizod.dataset.release_info.snapshot_block`),
    or its directory name alone when it records none."""
    bmrb_dir = Path(bmrb_dir)
    return ri.snapshot_block(bmrb_dir) or {"name": bmrb_dir.resolve().name}


def _records(path: Path) -> int:
    """Number of records (non-blank lines) of a ``scores.json``."""
    with path.open("rb") as fh:
        return sum(1 for line in fh if line.strip())


def make_stamp(scored_dir, bmrb_dir) -> dict:
    """The stamp of ``scored_dir`` (``<tier>/scores.json`` of every tier),
    scored from the snapshot ``bmrb_dir`` by this checkout."""
    scored_dir = Path(scored_dir)
    tiers = {}
    for tier in TIER_ORDER:
        path = scored_dir / tier / "scores.json"
        if not path.is_file():
            raise SystemExit(f"no scores for tier {tier}: {path}")
        tiers[tier] = {"records": _records(path), "sha256": file_sha256(path)}
    return {
        "pipeline_version": pipeline_version(),
        "commit": ri.code_commit(),
        "scoring_code_sha256": scoring_code_sha256(),
        "scoring_cache_version": scoring_cache_version(),
        "bmrb_parser_version": bmrb_parser_version(),
        "bmrb_snapshot": _snapshot(bmrb_dir),
        "tiers": tiers,
        "scope": ri.SCORING_SCOPE,
    }


def write_stamp(scored_dir, bmrb_dir) -> Path:
    """Write :func:`make_stamp` to ``<scored_dir>/SCORED_BY.json``."""
    path = Path(scored_dir) / STAMP
    path.write_text(json.dumps(make_stamp(scored_dir, bmrb_dir), indent=2) + "\n")
    return path


def read_stamp(scored_dir) -> dict | None:
    """The stamp of ``scored_dir``, None when it has none."""
    path = Path(scored_dir) / STAMP
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def problems(scored_dir, bmrb_dir=None, require_clean: bool = False) -> list[str]:
    """Why the scores in ``scored_dir`` may not be used by this checkout (empty
    when they may): no stamp, other scoring code or parser, another snapshot
    (when ``bmrb_dir`` is given), a ``scores.json`` changed after the stamp, or
    (``require_clean``) scores of uncommitted code."""
    scored_dir = Path(scored_dir)
    stamp = read_stamp(scored_dir)
    if stamp is None:
        return [f"{scored_dir} has no {STAMP}: the code that scored it is unknown"]
    out = []
    made_by = stamp.get("pipeline_version")
    if require_clean and (
        str(made_by).endswith("-dirty") or (stamp.get("commit") or {}).get("dirty")
    ):
        out.append(
            f"scored by {made_by}, from uncommitted code: a release names the "
            "clean commit that scored it"
        )
    if (
        stamp.get("scoring_code_sha256") != scoring_code_sha256()
        or stamp.get("scoring_cache_version") != scoring_cache_version()
    ):
        out.append(
            f"scored by {made_by}, whose scoring code differs from this checkout's"
        )
    if stamp.get("bmrb_parser_version") != bmrb_parser_version():
        out.append(
            f"scored by {made_by}, whose BMRB parser differs from this checkout's"
        )
    if bmrb_dir is not None:
        want, have = _snapshot(bmrb_dir), stamp.get("bmrb_snapshot") or {}
        keys = [k for k in ("name", "entry_list_sha256", "n_entries") if k in want]
        if any(have.get(k) != want[k] for k in keys):
            out.append(
                f"scored from snapshot {have.get('name')}, not {want.get('name')}"
            )
    for tier in TIER_ORDER:
        path = scored_dir / tier / "scores.json"
        recorded = (stamp.get("tiers") or {}).get(tier, {}).get("sha256")
        if not path.is_file():
            out.append(f"{path} is missing")
        elif recorded != file_sha256(path):
            out.append(f"{path} changed after the stamp was written")
    return out


def main(argv=None) -> None:
    """``write`` the stamp of a scored folder, or ``check`` it against this
    checkout (exit status 1 with the problems)."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=("write", "check"))
    ap.add_argument(
        "--scored-dir", type=Path, required=True, help="holds <tier>/scores.json"
    )
    ap.add_argument(
        "--bmrb-dir", type=Path, required=True, help="the BMRB snapshot scored"
    )
    ap.add_argument(
        "--require-clean",
        action="store_true",
        help="check: refuse scores of uncommitted code (a release build)",
    )
    args = ap.parse_args(argv)
    if args.action == "write":
        path = write_stamp(args.scored_dir, args.bmrb_dir)
        print(f"wrote {path} ({pipeline_version()})")
        return
    found = problems(args.scored_dir, args.bmrb_dir, args.require_clean)
    if found:
        raise SystemExit(
            "the scores cannot be used by this checkout:\n  " + "\n  ".join(found)
        )
    print(
        f"{args.scored_dir}: scored by {read_stamp(args.scored_dir)['pipeline_version']}, usable"
    )


if __name__ == "__main__":
    main()
