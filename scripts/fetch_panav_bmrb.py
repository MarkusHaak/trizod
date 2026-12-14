#!/usr/bin/env python3
"""Compute PANAV offsets locally for all BMRB entries.

Runs the PANAV JAR directly on local NMR-STAR files (~8 min for 17k entries)
instead of calling the BMRB API (~9 hours).

Besides ``<output>`` (one key per entry; null when PANAV returns no offsets) a
``<output stem>.meta.json`` records the BMRB snapshot the run read and the shift
lists PANAV failed on. A re-run resumes: it processes the missing and the failed
entries, and refuses an output made from another snapshot (or without a record).

Setup:
    curl -L -o tools/panav.jar https://raw.githubusercontent.com/bmrb-io/BMRB-API/master/server/wsgi/bmrbapi/submodules/panav/panav.jar

The jar has not changed since BMRB-API commit fb959a84 (17 October 2019): the
``tools/panav.jar`` used for the v0.4.3 runs (dated 14 April 2026) has the git
blob hash 2f897e667606dd5df2975e599e88904333503c45, that of the file at fb959a84
and on ``master`` (checked on 14 December 2026). Neither this script nor its
``.meta.json`` records the jar; to pin it, fetch it from that commit instead
of ``master``.

Usage:
    uv run python scripts/fetch_panav_bmrb.py
    uv run python scripts/fetch_panav_bmrb.py --input-dir data/raw/bmrb_entries --workers 8
"""

import argparse
import json
import logging
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pynmrstar

from trizod import paths

sys.path.insert(0, str(Path(__file__).resolve().parent / "figures" / "paper"))
import paper_config as pc

logger = logging.getLogger("panav_local")

# Flag for graceful shutdown on Ctrl+C
_shutdown = False


def _handle_sigint(signum, frame):
    global _shutdown
    if _shutdown:
        # Second Ctrl+C: force exit
        logger.warning("Force exit")
        os._exit(1)
    _shutdown = True
    logger.info("Shutting down gracefully (Ctrl+C again to force)...")


def _entry_id(entry_dir: Path) -> str:
    """The BMRB ID of an entry directory: bmr15000 → 15000."""
    return entry_dir.name[3:]


def parse_panav_json(text: str) -> dict:
    """PANAV's JSON; it prints shifts such as ``11.``, ``.87`` and ``000.000``, which JSON forbids."""
    number = r"([\[,:]\s*)(-?[\d.]+)(?=\s*[\],}])"
    return json.loads(re.sub(number, lambda m: m[1] + repr(float(m[2])), text))


def run_panav_on_entry(
    entry_dir: Path, panav_jar: str
) -> tuple[str, dict | None, list[str]]:
    """Run PANAV locally on an NMR-STAR entry directory.

    Returns (entry_id, result_dict, failures); result_dict is None when PANAV gives
    no offsets for any shift list, failures names the lists it could not be run on.
    """
    eid = _entry_id(entry_dir)
    str_files = sorted(entry_dir.glob("*.str"))
    if not str_files:
        return eid, None, []

    try:
        entry = pynmrstar.Entry.from_file(str(str_files[0]))
        loops = entry.get_loops_by_category("atom_chem_shift")
    except (OSError, ValueError) as e:  # ParsingError is a ValueError
        return eid, None, [f"parse error: {e}"]

    result = {"entry_id": eid, "shift_lists": {}}
    failures = []
    for i, loop in enumerate(loops):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".str", delete=False) as tmp:
            tmp.write(str(loop))
            tmp_path = tmp.name

        try:
            proc = subprocess.run(
                [
                    "java",
                    "-cp",
                    panav_jar,
                    "CLI",
                    "-f",
                    "star",
                    "-i",
                    tmp_path,
                    "-j",
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,  # a failing list is recorded below, not raised
            )
            if proc.returncode != 0:
                failures.append(
                    f"loop {i}: exit {proc.returncode}: {proc.stderr.strip()[:200]}"
                )
                continue
            data = parse_panav_json(proc.stdout)
        except (subprocess.TimeoutExpired, OSError, ValueError) as e:
            failures.append(f"loop {i}: {e}")
            continue
        finally:
            os.unlink(tmp_path)

        offsets = data.get("Reference offsets")
        outliers = data.get("Outliers") or []  # null when PANAV finds none
        if offsets:
            result["shift_lists"][str(i)] = {
                "offsets": offsets,
                "n_deviants": sum(1 for o in outliers if len(o) >= 4 and o[3] == "D"),
                "n_suspicious": sum(1 for o in outliers if len(o) >= 4 and o[3] == "S"),
            }

    return eid, result if result["shift_lists"] else None, failures


def meta_path(output_path: Path) -> Path:
    """The run record beside ``output_path``: snapshot and failed lists."""
    return output_path.with_suffix(".meta.json")


def load_existing(output_path: Path, snapshot: str) -> tuple[dict, dict]:
    """Previously computed (results, failed lists per entry), to resume from."""
    if not output_path.exists():
        return {}, {}
    meta_file = meta_path(output_path)
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
    if meta.get("snapshot") != snapshot:
        sys.exit(
            f"{output_path} was not made from this BMRB snapshot (or has no "
            f"{meta_file.name}): move it away, or pass another --output"
        )
    results = json.loads(output_path.read_text())
    logger.info("Loaded %d existing results from %s", len(results), output_path)
    return results, meta["failed"]


def save_results(results: dict, failed: dict, snapshot: str, output_path: Path):
    """Save results atomically (write to .tmp then rename).

    The record goes first: a failed entry in the results alone would count as done."""
    meta = {"snapshot": snapshot, "failed": failed}
    for path, data in ((meta_path(output_path), meta), (output_path, results)):
        tmp = path.with_suffix(".tmp")
        with tmp.open("w") as f:
            json.dump(data, f, indent=2, sort_keys=True)
        tmp.rename(path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute PANAV offsets locally using panav.jar"
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=paths.RAW_BMRB,
        help="Directory containing bmr* folders (default: data/raw/bmrb_entries)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=paths.EXT_PANAV,
        help="Output JSON file (default: data/external/panav_offsets.json)",
    )
    parser.add_argument(
        "--panav-jar",
        type=str,
        default="tools/panav.jar",
        help="Path to panav.jar (default: tools/panav.jar)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of parallel workers (default: 8)",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=500,
        help="Save checkpoint every N entries (default: 500)",
    )
    return parser.parse_args()


def _require_panav(panav_jar: str) -> None:
    """Stop unless ``panav_jar`` exists and java runs."""
    if not Path(panav_jar).exists():
        sys.exit(
            f"panav.jar not found at {panav_jar}. Download with:\n"
            "  curl -L -o tools/panav.jar https://raw.githubusercontent.com/"
            "bmrb-io/BMRB-API/master/server/wsgi/bmrbapi/submodules/panav/panav.jar"
        )
    try:
        subprocess.run(["java", "-version"], capture_output=True, check=True)
    except (OSError, subprocess.CalledProcessError) as e:
        sys.exit(f"java does not run: {e}")


def main():
    """Run PANAV on every entry not done yet, checkpointing as it goes."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s : %(message)s")
    args = _parse_args()
    _require_panav(args.panav_jar)

    entry_dirs = sorted(
        p for p in args.input_dir.iterdir() if p.is_dir() and p.name.startswith("bmr")
    )
    logger.info("Found %d entries", len(entry_dirs))

    # Resume from existing results
    snapshot = pc.snapshot_digest(args.input_dir)
    results, failed = load_existing(args.output, snapshot)
    done_ids = set(results) - set(failed)
    remaining = [d for d in entry_dirs if _entry_id(d) not in done_ids]
    logger.info("Remaining: %d", len(remaining))

    if not remaining:
        logger.info("All entries already processed")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)

    signal.signal(signal.SIGINT, _handle_sigint)

    completed = 0
    with_data = 0
    start_time = time.time()
    last_save = 0

    def _process_result(eid, data, failures):
        nonlocal completed, with_data, last_save
        results[eid] = data
        failed.pop(eid, None)
        if failures:
            failed[eid] = failures
            logger.warning("bmr%s: %s", eid, "; ".join(failures))
        completed += 1
        if data is not None:
            with_data += 1
        if completed - last_save >= args.save_every:
            save_results(results, failed, snapshot, args.output)
            last_save = completed
            elapsed = time.time() - start_time
            rate = completed / elapsed
            eta = (len(remaining) - completed) / rate
            logger.info(
                "[%d/%d] with_data=%d failed=%d | %.1f entries/s | ETA %.1fmin",
                completed,
                len(remaining),
                with_data,
                len(failed),
                rate,
                eta / 60,
            )

    if args.workers <= 1:
        for entry_dir in remaining:
            if _shutdown:
                break
            _process_result(*run_panav_on_entry(entry_dir, args.panav_jar))
    else:
        batch_size = args.workers * 4
        for batch_start in range(0, len(remaining), batch_size):
            if _shutdown:
                break
            batch = remaining[batch_start : batch_start + batch_size]

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {
                    pool.submit(run_panav_on_entry, d, args.panav_jar): d for d in batch
                }
                for future in as_completed(futures):
                    if _shutdown:
                        pool.shutdown(wait=False, cancel_futures=True)
                        break
                    _process_result(*future.result())

    save_results(results, failed, snapshot, args.output)
    elapsed = time.time() - start_time
    total_with_data = sum(1 for v in results.values() if v is not None)
    logger.info(
        "%s after %.1fmin. %d with PANAV data, %d without, of %d total; "
        "%d entries failed (retried on a re-run)",
        "Interrupted" if _shutdown else "Done",
        elapsed / 60,
        total_with_data,
        len(results) - total_with_data,
        len(results),
        len(failed),
    )


if __name__ == "__main__":
    main()
