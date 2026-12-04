"""Smoke tests to verify basic functionality before any refactoring."""

import argparse
import importlib
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from tests.conftest import BMRB_DIR, requires_bmrb_data
from trizod.cli.main import app


class TestCLI:
    def test_help_runs(self):
        result = subprocess.run(
            [sys.executable, "-m", "trizod.trizod", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "input-dir" in result.stdout
        assert "--rereference-mode" in result.stdout
        # Typer/Click renders enum choices as [none|lacs|potenci-only|both]
        # (argparse used {none,lacs,potenci-only,both}); assert each token so the
        # check is robust to the exact rendering.
        for choice in ("none", "lacs", "potenci-only", "both"):
            assert choice in result.stdout

    def test_trizod_entrypoint(self):
        result = subprocess.run(
            ["trizod", "--help"],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0


def _parse(monkeypatch, tmp_path, *argv):
    """``(exit code, output, args)`` of ``trizod <argv>``, with the args the
    score command would hand to ``run_scoring_pipeline``."""
    captured = {}
    monkeypatch.setattr(
        "trizod.trizod.run_scoring_pipeline", lambda args: captured.update(args=args)
    )
    base = ["--input-dir", str(tmp_path), "--output-prefix", str(tmp_path / "out")]
    base += ["--cache-dir", str(tmp_path / "cache")]
    result = CliRunner().invoke(app, [*base, *argv])
    return result.exit_code, result.output, captured.get("args")


class TestListOptions:
    """A list option takes one value per flag: repeated for several, "" clears it."""

    def test_repeated_flag_gives_a_length_range(self, monkeypatch, tmp_path):
        code, out, args = _parse(
            monkeypatch,
            tmp_path,
            *("--peptide-length-range", "5", "--peptide-length-range", "100"),
        )
        assert code == 0, out
        assert args.peptide_length_range == [5, 100]

    def test_a_third_length_is_refused(self, monkeypatch, tmp_path):
        argv = [a for v in ("5", "10", "100") for a in ("--peptide-length-range", v)]
        code, _, args = _parse(monkeypatch, tmp_path, *argv)
        assert code != 0 and args is None

    @pytest.mark.parametrize(
        "flag",
        [
            "--keywords-blacklist",
            "--perturbing-cosolvents",
            "--physical-state-blacklist",
        ],
    )
    def test_an_empty_value_clears_a_list(self, monkeypatch, tmp_path, flag):
        code, out, args = _parse(
            monkeypatch, tmp_path, "--filter-defaults", "strict", flag, ""
        )
        assert code == 0, out
        attr = flag.removeprefix("--").replace("-", "_")
        assert getattr(args, attr) == []

    def test_a_swallowed_flag_is_refused(self, monkeypatch, tmp_path):
        code, _, args = _parse(
            monkeypatch, tmp_path, "--keywords-blacklist", "--no-progress"
        )
        assert code != 0 and args is None

    def test_the_removed_alias_is_an_error(self, monkeypatch, tmp_path):
        code, _, args = _parse(monkeypatch, tmp_path, "--chemical-denaturants", "urea")
        assert code != 0 and args is None


class TestOffsetCorrection:
    """--no-offset-correction scores the deposited shifts, as before LACS."""

    @pytest.mark.parametrize(
        ("argv", "mode", "correction"),
        [
            ((), "both", True),
            (("--no-offset-correction",), "none", False),
            (("--no-offset-correction", "--rereference-mode", "lacs"), "lacs", False),
            (("--rereference-mode", "potenci-only"), "potenci-only", True),
        ],
    )
    def test_mode(self, monkeypatch, tmp_path, argv, mode, correction):
        code, out, args = _parse(monkeypatch, tmp_path, *argv)
        assert code == 0, out
        assert (args.rereference_mode, args.offset_correction) == (mode, correction)

    @pytest.mark.parametrize("mode", ["both", "potenci-only"])
    def test_a_contradiction_is_refused(self, monkeypatch, tmp_path, mode):
        code, _, args = _parse(
            monkeypatch, tmp_path, "--no-offset-correction", "--rereference-mode", mode
        )
        assert code != 0 and args is None


#: ``trizod dataset <command>`` -> the trizod.dataset module whose main() it runs
DATASET_COMMANDS = {
    "build": "build",
    "test-set": "testset",
    "redundancy": "redundancy",
    "representatives": "representatives",
    "package": "package_release",
    "deploy": "deploy_fasta",
    "export-jsonl": "export_jsonl",
    "test-crosswalk": "testset_crosswalk",
    "finalize": "finalize",
}


class _Parser(Exception):
    """Raised by a module's main() in place of parsing; carries its parser."""

    def __init__(self, parser):
        self.parser = parser


def _module_parser(monkeypatch, mod) -> argparse.ArgumentParser:
    def stop(self, args=None, namespace=None):
        raise _Parser(self)

    with monkeypatch.context() as m:
        m.setattr(argparse.ArgumentParser, "parse_args", stop)
        with pytest.raises(_Parser) as caught:
            mod.main([])
    return caught.value.parser


def test_every_dataset_command_is_tested():
    from trizod.cli.main import dataset_app

    assert {c.name for c in dataset_app.registered_commands} == set(DATASET_COMMANDS)


@pytest.mark.parametrize(("command", "module"), DATASET_COMMANDS.items())
def test_a_dataset_command_prints_the_module_help(capsys, monkeypatch, command, module):
    """The module's help, under the command's name (argparse's prog)."""
    mod = importlib.import_module(f"trizod.dataset.{module}")
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", [f"trizod dataset {command}"])
        with pytest.raises(SystemExit):
            mod.main(["--help"])
    expected = capsys.readouterr().out
    result = CliRunner().invoke(app, ["dataset", command, "--help"])
    assert result.exit_code == 0
    assert result.output == expected
    assert result.output.startswith(f"usage: trizod dataset {command} ")


@pytest.mark.parametrize(("command", "module"), DATASET_COMMANDS.items())
def test_every_module_option_reaches_the_module(monkeypatch, command, module):
    """The command defines no option of its own: every option of the module's
    argparse reaches its main() as given."""
    mod = importlib.import_module(f"trizod.dataset.{module}")
    argv = []
    for action in _module_parser(monkeypatch, mod)._actions:
        if not isinstance(action, argparse._HelpAction):
            for opt in action.option_strings:
                argv += [opt] if action.nargs == 0 else [opt, "x"]
    assert argv
    seen = {}
    monkeypatch.setattr(mod, "main", lambda a: seen.setdefault("argv", a))
    result = CliRunner().invoke(app, ["dataset", command, *argv])
    assert result.exit_code == 0, result.output
    assert seen["argv"] == argv


@pytest.mark.parametrize("command", DATASET_COMMANDS)
def test_an_option_no_module_defines_is_refused(command):
    result = CliRunner().invoke(app, ["dataset", command, "--no-such-option"])
    assert result.exit_code == 2
    assert "error:" in result.output


@requires_bmrb_data
class TestPipelineSingleEntry:
    """Test pipeline on a single BMRB entry."""

    def test_parse_bmrb_entry(self):
        import trizod.bmrb.bmrb as bmrb

        entry = bmrb.BmrbEntry("4493", BMRB_DIR / "bmr4493")
        assert entry.id == "4493"
        assert len(entry.entities) > 0
        assert len(entry.shift_tables) > 0

    def test_compute_scores_single_entry(self):
        import trizod.bmrb.bmrb as bmrb
        import trizod.potenci.potenci as potenci
        import trizod.scoring.scoring as scoring

        entry = bmrb.BmrbEntry("4493", BMRB_DIR / "bmr4493")
        peptide_shifts = entry.get_peptide_shifts()
        assert len(peptide_shifts) > 0

        for (_stID, _entity_assemID, entityID), (
            shifts,
            condID,
            _assemID,
            _sampleIDs,
        ) in peptide_shifts.items():
            entity = entry.entities[entityID]
            seq = entity.seq
            conds = entry.conditions[condID]
            temperature = conds.get_temperature()
            pH = conds.get_pH()
            ion = conds.get_ionic_strength()

            use_ph_corr = potenci.uses_ph_corr(pH)
            predshiftdct = potenci.get_pred_shifts(
                seq, temperature, pH, ion, use_ph_corr
            )
            ret = scoring.get_offset_corrected_shifts(seq, shifts, predshiftdct)
            assert ret is not None, "Score computation returned None"
            (
                weighted_diffs_final,
                abs_weighted_diffs_final,
                cmp_mask,
                outlier_mask_final,
                offsets_final,
                weighted_diffs_initial,
                abs_weighted_diffs_initial,
                outlier_mask_initial,
                offsets_initial,
                lacs_offsets,
                kept_atoms,
                lacs_fitted,
            ) = ret
            assert cmp_mask.any(), "No comparable backbone shifts found"
            break  # only test first peptide

    def test_emit_str_smoke(self, tmp_path):
        """End-to-end with --emit-str on BMRB 6968 produces a .str file."""
        import shutil

        src = BMRB_DIR / "bmr6968"
        if not src.exists():
            pytest.skip(f"BMRB entry {src} not on disk")

        work = tmp_path / "input"
        shutil.copytree(src, work / "bmr6968")
        out_dir = tmp_path / "out"
        cache_dir = tmp_path / "cache"
        out_dir.mkdir()
        cache_dir.mkdir()
        str_dir = tmp_path / "str_out"

        cmd = [
            sys.executable,
            "-m",
            "trizod.trizod",
            "--input-dir",
            str(work),
            "--output-prefix",
            str(out_dir / "test"),
            "--filter-defaults",
            "tolerant",
            "--cache-dir",
            str(cache_dir),
            "--emit-str",
            str(str_dir),
            "--processes",
            "1",
            "--no-progress",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, (
            f"trizod failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        emitted = list(str_dir.glob("bmr*_rereferenced.str"))
        assert len(emitted) >= 1
        assert "bmr6968" in emitted[0].name
        # the shift saveframe names the source entity, list and conditions, so
        # it validates against the NMR-STAR dictionary (source check N4)
        pynmrstar = pytest.importorskip("pynmrstar")
        parsed = pynmrstar.Entry.from_file(str(emitted[0]))
        (sf,) = parsed.get_saveframes_by_category("assigned_chemical_shifts")
        assert sf.validate() == []
        assert "." not in sf.get_tag("Sample_condition_list_ID")
        loop = sf.get_loop("_Atom_chem_shift")
        assert "." not in set(loop.get_tag("Entity_ID"))
