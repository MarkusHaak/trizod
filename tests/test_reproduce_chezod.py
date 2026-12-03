"""The CheZOD reproduction run (``scripts/validation/reproduce_chezod.py``).

RUN_INFO.json names the code that scored trizod_potenci_only.json; make_numbers
marks the CheZOD numbers STABLE from it. Only the scoring step writes it, with the
SHA-256 of the scores it wrote: a comparison re-run by later code must not
re-stamp scores of earlier code as its own.
"""

import importlib.util
import json
import types
from pathlib import Path

from trizod import paths, provenance

_spec = importlib.util.spec_from_file_location(
    "reproduce_chezod",
    paths.ROOT / "scripts" / "validation" / "reproduce_chezod.py",
)
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)


def _no_comparison(monkeypatch, tmp_path):
    summary = {"n": 0, "categories": {}, "mae_median": 0.0, "consistent_frac": 1.0}
    monkeypatch.setattr(rc, "PO", tmp_path / "trizod_potenci_only.json")
    monkeypatch.setattr(rc, "OUT", tmp_path)
    monkeypatch.setattr(rc, "BOTH", tmp_path / "released.json")
    monkeypatch.setattr(rc, "load_chezod", lambda _: {})
    monkeypatch.setattr(rc, "load_trizod", lambda _: {})
    monkeypatch.setattr(rc, "summarize", lambda *_: (summary, []))


def test_the_comparison_does_not_stamp_the_scores(tmp_path, monkeypatch, capsys):
    _no_comparison(monkeypatch, tmp_path)
    rc.PO.write_text("{}\n")
    info = tmp_path / "RUN_INFO.json"
    info.write_text(json.dumps({"what": "an earlier run"}))
    rc.main([])
    assert json.loads(info.read_text()) == {"what": "an earlier run"}
    assert "the code that scored it is unknown" in capsys.readouterr().out


def test_scoring_stamps_the_scores_it_wrote(tmp_path, monkeypatch):
    _no_comparison(monkeypatch, tmp_path)
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        prefix = cmd[cmd.index("--output-prefix") + 1]
        Path(f"{prefix}.json").write_text('{"ID": "1_1_1_1"}\n')

    monkeypatch.setattr(rc, "subprocess", types.SimpleNamespace(run=fake_run))
    run = tmp_path / "run"
    rc.main(["--score", str(tmp_path / "subset"), "--run-dir", str(run)])
    assert run / "trizod_potenci_only.json" == rc.PO
    (cmd,) = calls
    assert cmd[cmd.index("--rereference-mode") + 1] == "potenci-only"
    assert cmd[cmd.index("--input-dir") + 1] == str(tmp_path / "subset")
    info = json.loads((run / "RUN_INFO.json").read_text())
    assert info["scoring_cache_version"] == provenance.scoring_cache_version()
    assert info["bmrb_parser_version"] == provenance.bmrb_parser_version()
    assert info["potenci_only_sha256"] == provenance.file_sha256(rc.PO)
    assert rc.stamped(rc.PO)
    rc.PO.write_text('{"ID": "2_1_1_1"}\n')  # scores replaced after the stamp
    assert not rc.stamped(rc.PO)
