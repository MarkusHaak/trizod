"""How the rBMRB comparison scripts (``scripts/rbmrb/``) start: their flags and the
message for a missing input. No comparison is run; the output folders are moved
into a temporary directory first."""

import importlib
import sys

import pytest

from trizod import paths

pytest.importorskip("pyarrow")
pytest.importorskip("scipy")

sys.path.insert(0, str(paths.ROOT / "scripts" / "rbmrb"))
import analyse_deposited as ad
import analyse_panav as ap


@pytest.fixture
def panav_out(tmp_path, monkeypatch):
    """analyse_panav with its output and match folders in ``tmp_path`` (the match
    folder is missing, so a run that starts stops at its first input)."""
    monkeypatch.setattr(ap, "OUT", tmp_path / "panav")
    monkeypatch.setattr(ap, "MATCH", tmp_path / "match")
    return tmp_path / "panav"


def _main(monkeypatch, *flags):
    monkeypatch.setattr(sys, "argv", ["analyse_panav.py", *flags])
    return ap.main()


def test_analyse_panav_help_exits_without_running_the_analysis(
    panav_out, monkeypatch, capsys
):
    with pytest.raises(SystemExit) as err:
        _main(monkeypatch, "--help")
    assert err.value.code == 0
    assert "--refresh" in capsys.readouterr().out
    assert not panav_out.exists()


def test_analyse_panav_stops_on_an_unknown_flag(panav_out, monkeypatch, capsys):
    with pytest.raises(SystemExit) as err:
        _main(monkeypatch, "--refrsh")
    assert err.value.code == 2
    assert "--refrsh" in capsys.readouterr().err
    assert not panav_out.exists()


def test_analyse_panav_takes_refresh(panav_out, monkeypatch):
    """--refresh is parsed, so the run starts (and stops at the missing match folder)."""
    with pytest.raises(FileNotFoundError, match=r"lists\.parquet"):
        _main(monkeypatch, "--refresh")


def test_analyse_deposited_names_the_missing_makeshift_stats(tmp_path, monkeypatch):
    """Without makeshift's bmrb_stats.csv (nor its copy from an earlier run), the
    message names the file, where it goes and where it comes from."""
    monkeypatch.setattr(ad, "OUT", tmp_path / "deposited")
    monkeypatch.setattr(ad, "STATS_SRC", tmp_path / "makeshift_src" / "bmrb_stats.csv")
    monkeypatch.setattr(ad, "STATS_COPY", tmp_path / "deposited" / "copy.csv")
    with pytest.raises(SystemExit) as err:
        ad.load_stats()
    msg = str(err.value)
    assert str(tmp_path / "makeshift_src" / "bmrb_stats.csv") in msg
    assert "makeshift/data/bmrb_stats.csv" in msg and "1bee3eb" in msg


class _Started(Exception):
    """Raised by the first step of a script's analysis, in place of the step."""


def _start(*_args, **_kwargs):
    raise _Started


#: Per script: the module attributes its analysis touches first, replaced so
#: that a run that gets past the command line stops at once, writing nothing.
_FIRST_STEPS = {
    "analyse_deposited": ("load_stats",),
    "build_match": ("load_rbmrb",),
    "synth_numbers": ("B",),
    "fig_rbmrb_comparison": ("panel_a",),
}


@pytest.mark.parametrize("script", sorted(_FIRST_STEPS))
@pytest.mark.parametrize(("flag", "code"), [("--help", 0), ("--refrsh", 2)])
def test_a_script_reads_its_command_line_before_it_starts(
    script, flag, code, tmp_path, monkeypatch
):
    """``--help`` or a typo stops every comparison script before its analysis,
    as in analyse_panav."""
    if script == "fig_rbmrb_comparison":
        pytest.importorskip("matplotlib")
    mod = importlib.import_module(script)
    if hasattr(mod, "OUT"):
        monkeypatch.setattr(mod, "OUT", tmp_path / "out")
    for name in _FIRST_STEPS[script]:
        monkeypatch.setattr(mod, name, tmp_path / "missing" if name == "B" else _start)
    monkeypatch.setattr(sys, "argv", [f"{script}.py", flag])
    with pytest.raises(SystemExit) as err:
        mod.main()
    assert err.value.code == code
    assert not (tmp_path / "out").exists()
