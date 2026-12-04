"""Download the dated UniProt sequences for the chain-to-UniProt mapping.

Fetches every UniProtKB entry matching ``trizod.bmrb.uniprot_source.QUERY``
(Swiss-Prot, plus every entry UniProt links to a PDB or BMRB entry) and the
accessions the snapshot names, into one dated directory with a
``MANIFEST.json`` (release, query, size, SHA-256). Run it once per release,
next to the BMRB snapshot; the build itself never downloads. An accession the
build cannot find in the file is reported by the build: add it with
``--accessions`` to a new fetch.

Usage:
    uv run python scripts/fetch_uniprot_sequences.py \
        [--out-dir data/external/uniprot/<YYYY-MM-DD>] \
        [--bmrb-dir data/raw/bmrb_entries] [--accessions FILE ...]
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path

from trizod import paths
from trizod.bmrb import uniprot_source as us
from trizod.bmrb import xrefs as xr
from trizod.dataset.withdrawn import local_entry_ids


def snapshot_accessions(bmrb_dir: Path) -> set[str]:
    """Every UniProt accession any entry of the snapshot links to."""
    out = set()
    for entry in xr.load_xrefs(bmrb_dir, local_entry_ids(bmrb_dir)).values():
        for links in [entry.entry, *entry.entity.values()]:
            out.update(x.accession for x in links if x.db == xr.UNIPROT and x.accession)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    now = datetime.now(UTC)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=paths.DATA / "external" / "uniprot" / f"{now:%Y-%m-%d}",
        help="target directory (default: data/external/uniprot/<today>)",
    )
    ap.add_argument(
        "--bmrb-dir",
        type=Path,
        default=None,
        help="BMRB snapshot whose UniProt links are added to the query result",
    )
    ap.add_argument(
        "--accessions",
        type=Path,
        action="append",
        default=[],
        help="file with one UniProt accession per line to add (repeatable)",
    )
    args = ap.parse_args()
    if (args.out_dir / us.MANIFEST).exists():
        ap.error(f"{args.out_dir / us.MANIFEST} exists; sources are never overwritten")
    extra: set[str] = set()
    if args.bmrb_dir is not None:
        extra |= snapshot_accessions(args.bmrb_dir)
        print(f"{len(extra)} accessions linked from {args.bmrb_dir}")
    for path in args.accessions:  # normalised like the snapshot's (no isoform)
        lines = path.read_text().splitlines()
        extra |= {a for line in lines if (a := xr.normalize_uniprot(line))}
    print(f"{len(extra)} extra accessions in all; fetching {us.QUERY!r} ...")
    manifest = us.fetch(args.out_dir, f"{now:%Y-%m-%dT%H:%M:%SZ}", extra)
    info = manifest["files"][us.TABLE]
    statuses = manifest["statuses"]
    print(
        f"UniProt release {manifest['release']}: "
        f"{sum(statuses.values())} accessions {statuses}"
    )
    print(f"{us.TABLE} {info['bytes']:,d} B  sha256 {info['sha256'][:12]}")
    print(f"wrote {args.out_dir / us.MANIFEST}")


if __name__ == "__main__":
    main()
