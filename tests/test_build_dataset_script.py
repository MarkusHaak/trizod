"""scripts/build_dataset.sh, step 3 (threshold calibration) and its labels.

* compute.py gets every input of this build: the work dir (--build-dir), the
  snapshot (--bmrb-dir), the shift table and the X-ray chain table, so no
  TRIZOD_* variable of the caller selects another build; the paper
  configuration's build variables are unset for it and its caches go to the
  build's tmp/.
* The default labels are the dated label files under the data root
  (trizod.dataset.release_info); a missing label file stops the build before
  anything runs.
* Every Parquet build gets the dated UniProt sequences (--uniprot-source,
  default: release_info's folder under the data root); without them the build
  stops before anything runs.
* Step 2 builds the main table and the shift table in two processes side by
  side; either failing stops the build.
* The earlier test sets finalize crosswalks must lie under the data root; a
  missing one stops the build before anything runs.
"""

import re
import subprocess
from pathlib import Path

import pytest

from tests.test_leakage_coverage import (
    _run_build_script,
    earlier_test_sets,
    write_earlier_test_sets,
    write_stub_uv,
)
from trizod.dataset import release_info as ri

REPO = Path(__file__).resolve().parents[1]
#: The X-ray chain table, next to the X-ray labels.
XRAY_CHAINS = ri.XRAY_LABELS.parent / "chains_filtered.parquet"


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
    """build_dataset.sh without label flags and without mmseqs on PATH: it
    stops at the label check or, past it, at the mmseqs check. ``uniprot``: the
    data root holds the default UniProt folder; ``earlier``: the earlier test
    sets."""
    if earlier:
        write_earlier_test_sets(data)
    if uniprot:
        (data / ri.UNIPROT_SOURCE).mkdir(parents=True, exist_ok=True)
        (data / ri.UNIPROT_SOURCE / "MANIFEST.json").write_text("{}\n")
    bindir = tmp_path / "bare_bin"
    write_stub_uv(bindir, tmp_path / "bare_uv.log")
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
        ],
        env={"PATH": f"{bindir}:/usr/bin:/bin", "HOME": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,  # the callers assert the stop and its message
    )


def _write_labels(data: Path) -> None:
    for f in (ri.XRAY_LABELS, XRAY_CHAINS, ri.HETNOE_LABELS):
        (data / f).parent.mkdir(parents=True, exist_ok=True)
        (data / f).write_text("")


def test_a_missing_default_label_file_stops_the_build(tmp_path):
    data = tmp_path / "data_root"
    run = _bare_run(tmp_path, data)
    assert run.returncode != 0
    assert "missing calibration labels" in run.stderr
    assert str(data / ri.XRAY_LABELS) in run.stderr
    # the X-ray labels without their chain table are incomplete
    for f in (ri.XRAY_LABELS, ri.HETNOE_LABELS):
        (data / f).parent.mkdir(parents=True, exist_ok=True)
        (data / f).write_text("")
    run = _bare_run(tmp_path, data)
    assert run.returncode != 0
    assert "chains_filtered.parquet" in run.stderr


def test_the_default_labels_are_the_dated_label_files(tmp_path):
    data = tmp_path / "data_root"
    _write_labels(data)
    run = _bare_run(tmp_path, data)
    # past the label check: the next check wants mmseqs
    assert "missing calibration labels" not in run.stderr
    assert "mmseqs not found" in run.stderr


def test_a_missing_earlier_test_set_stops_the_build(tmp_path):
    data = tmp_path / "data_root"
    _write_labels(data)
    for missing in earlier_test_sets(data):
        write_earlier_test_sets(data)
        missing.unlink()
        run = _bare_run(tmp_path, data, earlier=False)
        assert run.returncode != 0
        assert f"missing {missing}, an earlier test set" in run.stderr
        assert "mmseqs not found" not in run.stderr  # stopped before


def test_every_parquet_build_gets_the_uniprot_sequences(tmp_path):
    calls, _ = _run_build_script(tmp_path)
    parquet = [c for c in calls if "build_parquet_dataset.py" in c]
    assert len(parquet) == 3
    default = tmp_path / "data_root" / ri.UNIPROT_SOURCE
    for call in parquet:
        assert f"--uniprot-source {default} " in call, call
    # an explicit folder replaces the default
    other = tmp_path / "uniprot_2030-01-01"
    other.mkdir()
    (other / "MANIFEST.json").write_text("{}\n")
    calls, _ = _run_build_script(tmp_path, "--uniprot-source", str(other))
    parquet = [c for c in calls if "build_parquet_dataset.py" in c]
    assert len(parquet) == 3
    assert all(f"--uniprot-source {other} " in c for c in parquet), parquet


def test_a_missing_uniprot_folder_stops_the_build(tmp_path):
    data = tmp_path / "data_root"
    run = _bare_run(tmp_path, data, uniprot=False)
    assert run.returncode != 0
    assert "--uniprot-source" in run.stderr
    assert str(data / ri.UNIPROT_SOURCE) in run.stderr
    assert "missing calibration labels" not in run.stderr  # stopped before
    # a folder that is no dated UniProt source
    empty = tmp_path / "empty"
    empty.mkdir()
    run = _bare_run(tmp_path, data, "--uniprot-source", str(empty), uniprot=False)
    assert run.returncode != 0
    assert f"{empty} has no MANIFEST.json" in run.stderr


def test_step_2_builds_the_two_tables_in_two_processes(tmp_path):
    calls, _ = _run_build_script(tmp_path)
    u = tmp_path / "out" / "parquet-uncalibrated"
    step2 = [
        c for c in calls if "build_parquet_dataset.py" in c and "--calibration" not in c
    ]
    main = [c for c in step2 if f" --out {u}/trizod_dataset.parquet" in c]
    shifts = [c for c in step2 if f" --shifts-out {u}/trizod_shifts.parquet" in c]
    assert len(step2) == 2 and len(main) == len(shifts) == 1
    assert "--shifts-out" not in main[0] and " --out " not in shifts[0]


@pytest.mark.parametrize(
    ("pattern", "table"),
    [
        ("*--shifts-out*", "the shift table"),
        ("*uncalibrated/trizod_dataset.parquet*", "the main table"),
    ],
)
def test_a_failing_table_of_step_2_stops_the_build(tmp_path, pattern, table):
    calls, run = _run_build_script(tmp_path, fail=pattern, check=False)
    assert run.returncode != 0
    assert f"step 2: {table} failed" in run.stderr
    # both tables ran to their end; nothing after step 2 did
    assert sum("build_parquet_dataset.py" in c for c in calls) == 2
    assert not any("framework/compute.py" in c for c in calls)


def _uv_run_commands(script: Path) -> list[tuple[list[str], str]]:
    """(uv options, command word) of every ``uv run`` call in ``script``."""
    calls = []
    for line in script.read_text().splitlines():
        words = line.split()
        if words[:1] == ["#"] or "uv" not in words:
            continue
        i = words.index("uv")
        if words[i + 1 : i + 2] != ["run"]:
            continue
        j, options = i + 2, []
        while j < len(words) and words[j].startswith("-"):
            takes_value = words[j] in ("--with", "--extra", "--group")
            options += words[j : j + 1 + takes_value]
            j += 1 + takes_value
        calls.append((options, words[j] if j < len(words) else ""))
    return calls


def test_an_overlaid_package_reaches_the_command():
    """``uv run --with pyarrow`` puts pyarrow in an overlay environment, but a
    console script of the project (``trizod``) runs the project's own
    interpreter, which does not see the overlay. So every command that needs
    an overlay starts Python itself (``python -m …`` or ``python script.py``)."""
    calls = _uv_run_commands(REPO / "scripts" / "build_dataset.sh")
    overlaid = [(o, cmd) for o, cmd in calls if "--with" in o]
    assert overlaid, "no uv run --with call found: the parser is out of date"
    assert [cmd for _, cmd in overlaid if cmd != "python"] == []


#: ``uv run --with <package> trizod …``: the console script under an overlay.
_CONSOLE_SCRIPT_UNDER_OVERLAY = re.compile(r"uv run (?:--with \S+ )+trizod\b")


def test_no_documented_command_runs_the_console_script_under_an_overlay():
    """The same holds for the commands the modules, scripts and docs tell a
    user to run, and for the hint an error message gives."""
    files = [REPO / "README.md", REPO / "CLAUDE.md"] + [
        p
        for top in ("trizod", "scripts", "docs")
        for p in sorted((REPO / top).rglob("*"))
        if p.suffix in {".py", ".md", ".sh"}
    ]
    hits = [
        f"{p.relative_to(REPO)}:{n}"
        for p in files
        for n, line in enumerate(p.read_text().splitlines(), 1)
        if _CONSOLE_SCRIPT_UNDER_OVERLAY.search(line)
    ]
    assert hits == []
