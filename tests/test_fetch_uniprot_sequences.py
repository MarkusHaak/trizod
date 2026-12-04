"""``scripts/fetch_uniprot_sequences.py`` starts (no download)."""

import subprocess
import sys

from trizod import paths

SCRIPT = paths.ROOT / "scripts" / "fetch_uniprot_sequences.py"


def test_help_runs_and_names_the_default_out_dir():
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "--out-dir" in out and "data/external/uniprot/<today>" in out
