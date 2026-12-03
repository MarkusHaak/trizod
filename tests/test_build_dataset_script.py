"""scripts/build_dataset.sh, step 3 (threshold calibration) and its labels.

* compute.py gets every input of this build: the work dir (--build-dir), the
  snapshot (--bmrb-dir), the shift table and the X-ray chain table, so no
  TRIZOD_* variable of the caller selects another build; the paper
  configuration's build variables are unset for it and its caches go to the
  build's tmp/.
* The default labels are the dated label folders under the data root; a
  missing label file stops the build before anything runs.
* Both Parquet builds get the dated UniProt sequences (--uniprot-source,
  default: the 2026-12-02 folder under the data root); without them the build
  stops before anything runs.
* The earlier test sets finalize crosswalks must lie under the data root; a
  missing one stops the build before anything runs.
"""

import subprocess
from pathlib import Path

from tests.test_leakage_coverage import (
    EARLIER_TEST_SETS,
    _run_build_script,
    write_earlier_test_sets,
)

REPO = Path(__file__).resolve().parents[1]
XRAY_DEFAULT = "threshold-calibration-2026-12-02/out/residues.parquet"
HETNOE_DEFAULT = (
    "threshold-calibration-hetnoe-2026-12-02/out/noe_residues_primary.parquet"
)
UNIPROT_DEFAULT = "data/external/uniprot/2026-12-02"


def test_calibration_takes_every_input_from_this_build(tmp_path):
    other = {
        "TRIZOD_BUILD_DIR": str(tmp_path / "other" / "build"),
        "TRIZOD_RELEASE_DIR": str(tmp_path / "other" / "release"),
        "TRIZOD_BUNDLE": str(tmp_path / "other" / "bundle"),
        "TRIZOD_REBUILD_LOG": str(tmp_path / "other" / "log"),
        "TRIZOD_SHIFTS_PARQUET": str(tmp_path / "other" / "shifts.parquet"),
        "TRIZOD_XRAY_CHAINS": str(tmp_path / "other" / "chains.parquet"),
    }
    calls, _ = _run_build_script(tmp_path, env_extra=other)
    out = tmp_path / "out"
    cal = next(c for c in calls if "framework/compute.py" in c)
    for arg in (
        f"--scored-dir {out}/root/data/interim/scored",
        f"--build-dir {out}/build",
        f"--bmrb-dir {tmp_path}/bmrb_entries_2030-01-01",
        f"--release {out}/parquet-uncalibrated/trizod_dataset.parquet",
        f"--shifts {out}/parquet-uncalibrated/trizod_shifts.parquet",
        f"--xray-labels {tmp_path}/xray.parquet",
        f"--xray-chains {tmp_path}/chains_filtered.parquet",
        f"--hetnoe-labels {tmp_path}/hetnoe.parquet",
        f"--out {out}/calibration",
    ):
        assert f"{arg} " in f"{cal} ", arg
    seen = (tmp_path / "compute.env").read_text().splitlines()
    assert f"TRIZOD_CACHE_DIR={out}/root/tmp" in seen
    for var in ("TRIZOD_BUILD_DIR", "TRIZOD_RELEASE_DIR", "TRIZOD_BUNDLE"):
        assert not any(line.startswith(f"{var}=") for line in seen), var


def _bare_run(tmp_path, data, *args, uniprot=True, earlier=True):
    """build_dataset.sh without label flags and without uv on PATH: it stops
    at the label check or, past it, at the uv check. ``uniprot``: the data
    root holds the default UniProt folder; ``earlier``: the earlier test sets."""
    if earlier:
        write_earlier_test_sets(data)
    if uniprot:
        (data / UNIPROT_DEFAULT).mkdir(parents=True, exist_ok=True)
        (data / UNIPROT_DEFAULT / "MANIFEST.json").write_text("{}\n")
    snap = tmp_path / "snap"
    snap.mkdir(exist_ok=True)
    (snap / "BMRB_SNAPSHOT.json").write_text("{}\n")
    xref = tmp_path / "xref"
    xref.mkdir(exist_ok=True)
    (xref / "MANIFEST.json").write_text("{}\n")
    for d in ("chezod", "chezod117"):
        (data / "data" / "external" / d).mkdir(parents=True, exist_ok=True)
    return subprocess.run(
        [
            "bash",
            str(REPO / "scripts" / "build_dataset.sh"),
            "--bmrb-dir",
            str(snap),
            "--xref-sources",
            str(xref),
            "--out",
            str(tmp_path / "out"),
            "--data-root",
            str(data),
            *args,
        ],  # fmt: skip
        env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
    )


def test_a_missing_default_label_file_stops_the_build(tmp_path):
    data = tmp_path / "data_root"
    run = _bare_run(tmp_path, data)
    assert run.returncode != 0
    assert "missing calibration labels" in run.stderr
    assert XRAY_DEFAULT in run.stderr
    # the X-ray labels without their chain table are incomplete
    interim = data / "data" / "interim"
    for f in (XRAY_DEFAULT, HETNOE_DEFAULT):
        (interim / f).parent.mkdir(parents=True, exist_ok=True)
        (interim / f).write_text("")
    run = _bare_run(tmp_path, data)
    assert run.returncode != 0
    assert "chains_filtered.parquet" in run.stderr


def test_the_default_labels_are_the_dated_label_folders(tmp_path):
    data = tmp_path / "data_root"
    interim = data / "data" / "interim"
    for f in (
        XRAY_DEFAULT,
        "threshold-calibration-2026-12-02/out/chains_filtered.parquet",
        HETNOE_DEFAULT,
    ):
        (interim / f).parent.mkdir(parents=True, exist_ok=True)
        (interim / f).write_text("")
    run = _bare_run(tmp_path, data)
    # past the label check: the next check wants uv
    assert "missing calibration labels" not in run.stderr
    assert "uv not found" in run.stderr


def test_a_missing_earlier_test_set_stops_the_build(tmp_path):
    data = tmp_path / "data_root"
    interim = data / "data" / "interim"
    for f in (
        XRAY_DEFAULT,
        "threshold-calibration-2026-12-02/out/chains_filtered.parquet",
        HETNOE_DEFAULT,
    ):
        (interim / f).parent.mkdir(parents=True, exist_ok=True)
        (interim / f).write_text("")
    for missing in EARLIER_TEST_SETS:
        write_earlier_test_sets(data)
        (data / missing).unlink()
        run = _bare_run(tmp_path, data, earlier=False)
        assert run.returncode != 0
        assert f"missing {data / missing}" in run.stderr
        assert "uv not found" not in run.stderr  # stopped before


def test_both_parquet_builds_get_the_uniprot_sequences(tmp_path):
    calls, _ = _run_build_script(tmp_path)
    parquet = [c for c in calls if "build_parquet_dataset.py" in c]
    assert len(parquet) == 2
    default = tmp_path / "data_root" / UNIPROT_DEFAULT
    for call in parquet:
        assert f"--uniprot-source {default} " in call, call
    # an explicit folder replaces the default
    other = tmp_path / "uniprot_2030-01-01"
    other.mkdir()
    (other / "MANIFEST.json").write_text("{}\n")
    calls, _ = _run_build_script(tmp_path, "--uniprot-source", str(other))
    parquet = [c for c in calls if "build_parquet_dataset.py" in c]
    assert all(f"--uniprot-source {other} " in c for c in parquet), parquet


def test_a_missing_uniprot_folder_stops_the_build(tmp_path):
    data = tmp_path / "data_root"
    run = _bare_run(tmp_path, data, uniprot=False)
    assert run.returncode != 0
    assert "--uniprot-source" in run.stderr
    assert UNIPROT_DEFAULT in run.stderr
    assert "missing calibration labels" not in run.stderr  # stopped before
    # a folder that is no dated UniProt source
    empty = tmp_path / "empty"
    empty.mkdir()
    run = _bare_run(tmp_path, data, "--uniprot-source", str(empty), uniprot=False)
    assert run.returncode != 0
    assert f"{empty} has no MANIFEST.json" in run.stderr
