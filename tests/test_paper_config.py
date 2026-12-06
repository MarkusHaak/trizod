"""Unit tests of the paper-figure helpers in ``scripts/figures/paper/``.

Build selection and input-keyed caches (``paper_config``), the shared "perturbed" rule and
the float32 readers (``style_paper``), the raw NMR-STAR scan (``paper_raw_scan``), the
replicate analyses (``fig3_replicates``) and small pure helpers of single generators
(S3, S5, S6, S10, S15, Fig. 4d). The generators themselves need the release data and are
not run here."""

import json
import sys
from pathlib import Path

import pytest

PAPER = Path(__file__).resolve().parents[1] / "scripts" / "figures" / "paper"
sys.path.insert(0, str(PAPER))

import paper_config as pc  # noqa: E402

BUILD_VARS = pc.BUILD_VARS


def _clear_env(monkeypatch):
    for v in (
        *BUILD_VARS,
        "TRIZOD_DATA_ROOT",
        "TRIZOD_PKL_DIR",
        "TRIZOD_DRAW_DIR",
        "TRIZOD_CHEZOD_VER",
        "TRIZOD_THRESHOLD_FRAMEWORK_DIR",
        "TRIZOD_MMSEQS",
    ):
        monkeypatch.delenv(v, raising=False)


def test_default_is_build_of_record(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    b = pc.resolve(tmp_path)
    assert b.release == pc.CHECKOUT / "data" / pc.RECORD_RELEASE
    assert pc.RECORD_VERSION in str(b.release)
    assert b.bundle == b.build / "release_bundle" / pc.RECORD_BUNDLE
    assert b.log == pc.RECORD_DIR / pc.RECORD_LOG
    assert b.pkl == tmp_path / "tmp" / "bmrb_entries"
    assert b.chezod_ver == tmp_path / "data" / "interim" / "chezod_verification"
    assert b.pq_main.name == "trizod_dataset.parquet"


def test_env_overrides(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    for v in BUILD_VARS:
        monkeypatch.setenv(v, str(tmp_path / v))
    monkeypatch.setenv("TRIZOD_PKL_DIR", str(tmp_path / "pkl"))
    monkeypatch.setenv("TRIZOD_CHEZOD_VER", str(tmp_path / "chezod_run"))
    b = pc.resolve(tmp_path)
    assert b.build == tmp_path / "TRIZOD_BUILD_DIR"
    assert b.release == tmp_path / "TRIZOD_RELEASE_DIR"
    assert b.bundle == tmp_path / "TRIZOD_BUNDLE"
    assert b.log == tmp_path / "TRIZOD_REBUILD_LOG"
    assert b.pkl == tmp_path / "pkl"
    assert b.chezod_ver == tmp_path / "chezod_run"


def test_partial_build_override_fails(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    monkeypatch.setenv("TRIZOD_BUILD_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="TRIZOD_RELEASE_DIR"):
        pc.resolve(tmp_path)


def test_keyed_json_recomputes_on_new_inputs(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"n": len(calls)}

    p = tmp_path / "c.json"
    assert pc.keyed_json(p, {"snapshot": "a"}, compute) == {"n": 1}
    assert pc.keyed_json(p, {"snapshot": "a"}, compute) == {"n": 1}  # hit
    assert pc.keyed_json(p, {"snapshot": "b"}, compute) == {"n": 2}  # new input
    assert pc.keyed_json(p, {"snapshot": "b"}, compute, refresh=True) == {"n": 3}
    assert json.loads(p.read_text())["_inputs"] == {"snapshot": "b"}


def test_unkeyed_legacy_cache_is_ignored(tmp_path):
    p = tmp_path / "raw_scan.json"
    p.write_text(json.dumps({"_version": 3, "entries": {"1": {}}}))
    assert pc.read_keyed(p, {"snapshot": "a"}) is None


def test_snapshot_digest_follows_snapshot_record(tmp_path):
    (tmp_path / "bmr1").mkdir()
    d0 = pc.snapshot_digest(tmp_path)
    raw2 = tmp_path / "other"
    (raw2 / "bmr1").mkdir(parents=True)
    (raw2 / "BMRB_SNAPSHOT.json").write_text('{"retrieved": "2026-11-11"}')
    assert pc.snapshot_digest(raw2) != d0


def test_filter_defaults_reads_the_pipeline_table():
    """The child-process reader gives ``trizod.trizod.filter_defaults`` per tier: lists for
    ranges and token lists, an infinite float for an open bound."""
    from trizod.trizod import filter_defaults as f

    cols = [
        "pH-range",
        "min-backbone-shift-types",
        "max-offset",
        "perturbing-cosolvents",
    ]
    fd = pc.filter_defaults(cols)
    assert list(fd) == list(f.index)
    for t in f.index:
        assert fd[t] == {c: f.loc[t, c] for c in cols}
    assert fd["unfiltered"]["max-offset"] == float("inf")


def test_code_digest_tracks_source():
    def f():
        return 1

    def g():
        return 2

    assert pc.code_digest(f) == pc.code_digest(f)
    assert pc.code_digest(f) != pc.code_digest(g)


def test_is_perturbed_rule():
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    import style_paper as sp

    df = pd.DataFrame(
        {
            "physical_state": ["native", "Denatured", None, "native", "native", "native", "native"],
            "sample_state_evidence": ["solution", "solution", "solution", "solid", "solution", "solution", None],
            "membrane_mimetic": [None, None, None, None, "DPC", "DPC", None],
            # the verdict, not the class list, decides (a sub-CMC additive is listed)
            "membrane_mimetic_sample": [False, False, None, False, True, False, False],
            "cosolvent_evidence": [False, False, None, False, False, True, False],
            "pressure_bar": [1.0, None, None, None, None, None, 400.0],
        }
    )  # fmt: skip
    assert sp.is_perturbed(df).tolist() == [False, True, False, True, True, True, True]
    # Fig. 1a passes the raw-file cosolvent evidence; the pressure is the release's
    raw = sp.is_perturbed(df, cosolvent=[False] * 7).tolist()
    assert raw == [False, True, False, True, True, False, True]
    with pytest.raises(TypeError):
        sp.is_perturbed(df, pressure_bar=[1.0] * 7)
    # states=False: the one-factor pairs match the state instead of excluding it
    assert sp.is_perturbed(df, states=False).tolist()[1] is False
    assert sp.HIGH_PRESSURE_BAR == 400.0


def test_checkout_label_names_no_home_folder(tmp_path):
    """Labels written into shared files are relative to the main checkout, also from a
    worktree nested in it and for a build folder beside the data root."""
    main = tmp_path / "trizod"
    (main / ".git").mkdir(parents=True)
    wt = main / ".claude" / "worktrees" / "w"
    wt.mkdir(parents=True)
    (wt / ".git").write_text("gitdir: elsewhere")
    log = main / "data" / "interim" / "rebuild" / "run.log"
    assert pc.checkout_label(log, repo=wt) == "data/interim/rebuild/run.log"
    assert pc.checkout_label(wt / "docs" / "a.md", repo=wt) == "docs/a.md"
    assert pc.checkout_label(main / "docs" / "a.md", repo=main) == "docs/a.md"
    outside = tmp_path / "other" / "x.csv"
    assert pc.checkout_label(outside, repo=wt) == str(outside)


def test_stale_default_build_stops(monkeypatch, tmp_path, capsys):
    """The build of record must be the dataset version the code describes; a build the
    variables select may be an older one and only gets a note."""
    _clear_env(monkeypatch)
    monkeypatch.setattr(pc, "current_version", lambda: "9.9.9")
    record = pc.resolve(pc.RECORD_DIR / "root")
    monkeypatch.setattr(pc, "is_default", lambda b: b is record)
    with pytest.raises(SystemExit, match="stale"):
        pc.require_current(record, "0.4.2")
    pc.require_current(record, "9.9.9")  # current: no complaint
    for v in BUILD_VARS:
        monkeypatch.setenv(v, str(tmp_path / v))
    other = pc.resolve(tmp_path)
    pc.require_current(other, "0.4.2")
    assert "NOTE" in capsys.readouterr().err


def test_framework_dir_belongs_to_the_build(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    assert pc.framework_dir() == pc.CHECKOUT / "data" / pc.RECORD_FRAMEWORK
    for v in BUILD_VARS:
        monkeypatch.setenv(v, str(tmp_path / v))
    with pytest.raises(SystemExit, match="TRIZOD_THRESHOLD_FRAMEWORK_DIR"):
        pc.framework_dir()
    monkeypatch.setenv("TRIZOD_THRESHOLD_FRAMEWORK_DIR", str(tmp_path / "fw"))
    assert pc.framework_dir() == tmp_path / "fw"


def test_release_digest_follows_the_parquets(tmp_path):
    rel = tmp_path / "release"
    rel.mkdir()
    (rel / "trizod_dataset.parquet").write_bytes(b"a")
    (rel / "trizod_shifts.parquet").write_bytes(b"b")
    b = pc.Build(*(tmp_path,) * 2, rel, *(tmp_path,) * 5)
    d0 = pc.release_digest(b)
    rel2 = tmp_path / "release2"
    rel2.mkdir()
    (rel2 / "trizod_dataset.parquet").write_bytes(b"c")
    (rel2 / "trizod_shifts.parquet").write_bytes(b"b")
    assert pc.release_digest(pc.Build(*(tmp_path,) * 2, rel2, *(tmp_path,) * 5)) != d0


def _fake_mmseqs(tmp_path, version: str) -> str:
    exe = tmp_path / f"mmseqs_{version}"
    exe.write_text(f"#!/bin/sh\necho {version}\n")
    exe.chmod(0o755)
    return str(exe)


def test_require_mmseqs_stops_on_another_version(monkeypatch, tmp_path):
    _clear_env(monkeypatch)
    good = _fake_mmseqs(tmp_path, "18-8cc5c")
    assert pc.require_mmseqs(pc.RELEASE_MMSEQS, good) == "18-8cc5c"
    bad = _fake_mmseqs(tmp_path, "20-ae60e")
    with pytest.raises(SystemExit, match="20-ae60e"):
        pc.require_mmseqs(pc.RELEASE_MMSEQS, bad)
    monkeypatch.setenv("TRIZOD_MMSEQS", bad)
    assert pc.mmseqs_exe() == bad
    assert pc.mmseqs_label(bad) == "MMseqs2 20-ae60"  # no tools folder: 7 characters


def test_mmseqs_release_is_the_dataset_build_s():
    """One record of the release MMseqs2: paper_config reads trizod.dataset.mmseqs."""
    from trizod.dataset import mmseqs as mm

    assert pc.RELEASE_MMSEQS is mm.RELEASE_MMSEQS
    assert pc.mmseqs_build is mm.mmseqs_build and pc.mmseqs_version is mm.mmseqs_version


def test_build_mmseqs_checks_the_manifest_version(monkeypatch, tmp_path):
    """build_mmseqs: the binary and its version, stopping unless the bundle's MANIFEST
    records that MMseqs2 build for the leakage search."""
    _clear_env(monkeypatch)
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    b = pc.Build(tmp_path, tmp_path, tmp_path, bundle, *(tmp_path,) * 4)
    (bundle / "MANIFEST.json").write_text(
        json.dumps({"leakage": {"mmseqs_version": "18.8cc5c"}})
    )
    good = _fake_mmseqs(tmp_path, "18-8cc5c")
    assert pc.build_mmseqs(b, good) == (good, "18-8cc5c")
    monkeypatch.setenv("TRIZOD_MMSEQS", good)
    assert pc.build_mmseqs(b) == (good, "18-8cc5c")
    (bundle / "MANIFEST.json").write_text(
        json.dumps({"leakage": {"mmseqs_version": "20-ae60e"}})
    )
    with pytest.raises(SystemExit, match="the build used 20-ae60e"):
        pc.build_mmseqs(b)


def test_mmseqs_on_path_runs_the_given_binary(monkeypatch, tmp_path):
    """trizod.dataset.mmseqs runs the mmseqs on PATH: inside the block that is the given
    binary (whatever its file name), checked; PATH is restored after."""
    import os

    from trizod.dataset import mmseqs as mm

    exe = _fake_mmseqs(tmp_path, "18-8cc5c")
    path0 = os.environ.get("PATH", "")
    with pc.mmseqs_on_path(exe, "18-8cc5c"):
        assert mm.mmseqs_version() == "18-8cc5c"
    assert os.environ.get("PATH", "") == path0
    with (
        pytest.raises(SystemExit, match="18-8cc5c"),
        pc.mmseqs_on_path(exe, "20-ae60e"),
    ):
        raise AssertionError("ran another MMseqs2")
    assert os.environ.get("PATH", "") == path0
    with (
        pytest.raises(SystemExit, match="not found"),
        pc.mmseqs_on_path(str(tmp_path / "missing"), "18-8cc5c"),
    ):
        pass


def test_widen_reads_float32_as_stored():
    """A float32 G of 0.35 or 0.70 is at the cut, not just below it; float32 pH values
    6.8 and 6.6 are 0.2 apart, not more (fig3_replicates, fig4d_bound, supp_s10)."""
    pytest.importorskip("matplotlib")
    np = pytest.importorskip("numpy")
    import style_paper as sp

    g = np.array([0.35, 0.7, 0.15, np.nan], np.float32)
    assert np.asarray(g, float)[0] < sp.G_DIS  # the artefact
    w = sp.widen(g)
    assert w.dtype == np.float64
    assert (w[:3] >= [sp.G_DIS, sp.G_CONF, sp.G_ORD]).all()
    assert np.isnan(w[3])
    assert (sp.arr([np.float32(0.35), None]) >= sp.G_DIS).tolist() == [True, False]
    assert (sp.arr(list(g)) >= sp.G_DIS)[0]
    assert sp.arr([0.1, None, 2]).tolist()[::2] == [0.1, 2.0]
    ph = np.array([6.8, 6.6, 7.4, 7.2], np.float32)
    assert sp.abs_diff(ph[0], ph[1]) <= 0.2
    assert sp.abs_diff(ph[2:], ph[:2]).tolist() == [0.6, 0.6]
    assert sp.abs_diff(np.float32(298.0), np.nan) != sp.abs_diff(0, 0)  # NaN stays NaN


_STR = """data_1
save_entry_information
   _Entry.ID 1
   _Entry.Submission_date 2020-01-01
save_

save_sample_conditions_1
   _Sample_condition_list.ID 1
   loop_
      _Sample_condition_variable.Type
      _Sample_condition_variable.Val
      _Sample_condition_variable.Val_units

      pH 6.5 pH
{temperature}
   stop_
save_

save_assigned_chem_shift_list_1
   _Assigned_chem_shift_list.ID 1
   _Assigned_chem_shift_list.Sample_condition_list_ID 1
save_
"""


class _Serial:
    """ProcessPoolExecutor stand-in: maps in this process."""

    def __init__(self, *a, **k):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, f, it, chunksize=1):
        return map(f, it)


def test_raw_scan_reads_the_given_snapshot(monkeypatch, tmp_path):
    """chain_deposited(raw_dir=...) scans that snapshot (style_paper.RAW_BMRB untouched),
    and each snapshot keeps its own cache file."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pynmrstar")
    import paper_raw_scan as rs
    import style_paper as sp

    monkeypatch.setattr(sp, "TMP", tmp_path / "cache")
    monkeypatch.setattr(rs, "ProcessPoolExecutor", _Serial)
    snaps = {}
    for name, temp in (("a", "      temperature 298 K"), ("b", "")):
        d = tmp_path / name
        (d / "bmr1").mkdir(parents=True)
        (d / "BMRB_SNAPSHOT.json").write_text(json.dumps({"snapshot": name}))
        (d / "bmr1" / "bmr1_3.str").write_text(_STR.format(temperature=temp))
        snaps[name] = d
    raw0 = sp.RAW_BMRB
    a = rs.chain_deposited(["1"], ["1"], raw_dir=snaps["a"])
    b = rs.chain_deposited(["1"], ["1"], raw_dir=snaps["b"])
    assert raw0 == sp.RAW_BMRB
    assert a[0]["ph"] and a[0]["temperature"]
    assert b[0]["ph"] and not b[0]["temperature"]
    files = {rs.cache_file(n, d) for n in ("raw_scan", "deposited_pipeline") for d in snaps.values()}  # fmt: skip
    assert len(files) == 4 and all(f.exists() for f in files)
    assert rs.chain_deposited(["1"], ["1"], raw_dir=snaps["a"]) == a  # cached


def test_loop_rows_reads_star_quotes(tmp_path):
    """A quote closes only before whitespace in NMR-STAR ('baker's yeast'), and a family
    name O'Neil is one token; the shlex parse lost the whole loop."""
    pytest.importorskip("matplotlib")
    import paper_raw_scan as rs

    chunk = """save_natural_source
   _Entity_natural_src_list.Sf_category   natural_source
   loop_
      _Entity_natural_src.ID
      _Entity_natural_src.Entity_ID
      _Entity_natural_src.Organism_name_scientific
      _Entity_natural_src.Organism_name_common

      1 1 'Saccharomyces cerevisiae' 'baker's yeast'
      2 2 "Homo sapiens" .
   stop_
save_
"""
    rows = rs._loop_rows(chunk, "Entity_natural_src")
    assert [r["Organism_name_scientific"] for r in rows] == [
        "Saccharomyces cerevisiae",
        "Homo sapiens",
    ]
    assert rows[0]["Organism_name_common"] == "baker's yeast"
    authors = """   loop_
      _Entry_author.Ordinal
      _Entry_author.Given_name
      _Entry_author.Family_name

      1 Sean O'Donoghue
      2 Maria D'Onofrio
   stop_
"""
    rows = rs._loop_rows(authors, "Entry_author")
    assert [r["Family_name"] for r in rows] == ["O'Donoghue", "D'Onofrio"]
    assert rs._loop_rows("no loop here", "Entry_author") == []
    broken = authors.replace("2 Maria D'Onofrio", "2 Maria")
    with pytest.raises(ValueError, match="cannot parse the _Entry_author loop"):
        rs._loop_rows(broken, "Entry_author")


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        pytest.param("pressure                    [0, 400) bar :         13          9",
                     ("pressure", "[0, 400) bar", 13, 9), id="open-threshold"),
        pytest.param("membrane mimetic                         :       1280        746",
                     ("membrane mimetic", None, 1280, 746), id="no-threshold"),
        pytest.param("physical state               [16 denied] :        227          7",
                     ("physical state", "[16 denied]", 227, 7), id="token-count"),
        pytest.param("temperature               [273.0, 323.0] :        249         72",
                     ("temperature", "[273.0, 323.0]", 249, 72), id="closed-range"),
    ],
)  # fmt: skip
def test_filter_log_rows_with_open_threshold(line, expected):
    """Fig. S3b: '[0, 400) bar' is a threshold, not part of the label; every row of the
    filter-loss report splits into label, threshold and the two counts."""
    pytest.importorskip("matplotlib")
    import supp_s3_filter_losses as s3

    m = s3._ROW.match(line)
    assert (m["label"].strip(), m["thr"], int(m["a"]), int(m["b"])) == expected


def test_pressure_and_membrane_criteria_are_rows_of_s3b():
    """Fig. S3b: the pressure and membrane-mimetic criteria are rows of the panel."""
    pytest.importorskip("matplotlib")
    import supp_s3_filter_losses as s3

    listed = {k for _sec, items in s3.PRE_ROWS for k, _lab in items}
    assert {"pressure", "membrane mimetic"} <= listed


def test_open_last_year_bin():
    """Fig. S5b: every deposition from 2021 on is in the last bin (2026 included)."""
    pytest.importorskip("matplotlib")
    import supp_s5_composition as s5

    assert s5.year_bin(2026) == s5.year_bin(2021) == s5.YEAR_BINS[-1][2]
    assert s5.year_bin(1995) == s5.YEAR_BINS[0][2]
    assert all(s5.year_bin(y) is not None for y in range(1980, 2040))


def test_condition_classes_at_their_edges():
    """Fig. 4a: |dpH| <= 0.2 and |dT| <= 2 K hold at the edge for float32 values."""
    pytest.importorskip("matplotlib")
    np = pytest.importorskip("numpy")
    import fig3_replicates as fr
    import style_paper as sp

    ph = np.array([6.8, 6.6, 7.4, 7.2, 5.0], np.float32)
    T = np.array([299.0, 299.0, 298.15, 300.15, 308.15], np.float32)

    def cls(i, j):
        return fr.condition_class(
            float(sp.abs_diff(ph[i], ph[j])), float(sp.abs_diff(T[i], T[j]))
        )

    assert cls(0, 1) == "same"  # 6.8 vs 6.6: 0.2 apart, not 0.2000002
    assert cls(2, 3) == "same"  # 7.4 vs 7.2 and 2 K
    assert cls(3, 4) == "different"  # |dpH| 2.2
    assert cls(0, 2) is None  # |dpH| 0.6: neither class
    assert fr.condition_class(float("nan"), 0.0) is None


def test_sequence_members_are_the_bootstrap_units():
    """The sequence bootstrap resamples sequences: sorted unique sequences, each with the
    positions of all its rows."""
    pytest.importorskip("matplotlib")
    np = pytest.importorskip("numpy")
    import fig3_replicates as fr

    uniq, members = fr.sequence_members(np.array(["b", "a", "b", "c", "a"]))
    assert uniq.tolist() == ["a", "b", "c"]
    assert [m.tolist() for m in members] == [[1, 4], [0, 2], [3]]


# 5 resamples of 8 sequences: a cell whose sequences miss every resample has only NaN
# bootstrap values, and nanpercentile warns on its CI
@pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")
def test_class_matched_ratio_keeps_its_own_reference():
    """condRatioAcrossStudy: the across-study different-condition pairs are re-weighted to
    the across-study same-condition pairs, and the ratio divides by those (weight 1), not by
    the same pairs re-weighted to the within-study profile."""
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    import fig3_replicates as fr

    rows = []
    # within: same pairs at |dk| bin 0 (0.1), different at bin 0 too
    for i in range(4):
        rows.append((f"s{i}", "same", "within", 0.1, 1.0))
        rows.append((f"s{i}", "different", "within", 0.1, 2.0))
    # across: same pairs at |dk| 5 (bin 4) with median 3.0; different at |dk| 5 too
    for i in range(4, 8):
        rows.append((f"s{i}", "same", "across", 5.0, 3.0))
        rows.append((f"s{i}", "different", "across", 5.0, 6.0))
    C = pd.DataFrame(
        rows, columns=["sequence", "cond", "study", "mean_absdk", "pair_mean_absdg"]
    )
    out = fr.boot_study_conditions(C, matched="class", n_boot=5)
    r = out["ratios"]
    assert r["cond_within"]["est"] == pytest.approx(2.0)
    assert r["cond_across"]["est"] == pytest.approx(2.0)  # 6 / 3, both on one profile
    assert r["interaction"]["est"] == pytest.approx(1.0)


def test_class_matched_cells_are_the_ratios_dots():
    """Fig. 4a: each study group's ratio is the ratio of its two cell medians (the two dots
    drawn under it). The across-study same-condition cell is unweighted, the reference of
    cond_across; study_same keeps those pairs re-weighted to the within-study profile."""
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    import fig3_replicates as fr

    rows = []
    for i in range(4):  # within: same at |dk| bin 0, different at bin 0
        rows.append((f"w{i}", "same", "within", 0.1, 1.0))
        rows.append((f"w{i}", "different", "within", 0.1, 2.0))
    # across: same-condition pairs in two |dk| bins with different medians; the
    # re-weighting to the within-study profile (bin 0 only) keeps only the bin-0 ones
    for i in range(4):
        rows.append((f"a{i}", "same", "across", 0.1, 2.0))
        rows.append((f"a{i}", "same", "across", 5.0, 4.0))
        rows.append((f"a{i}", "same", "across", 5.0, 4.0))
        rows.append((f"a{i}", "different", "across", 0.1, 6.0))
        rows.append((f"a{i}", "different", "across", 5.0, 6.0))
    C = pd.DataFrame(
        rows, columns=["sequence", "cond", "study", "mean_absdk", "pair_mean_absdg"]
    )
    out = fr.boot_study_conditions(C, matched="class", n_boot=5)
    cells, r = out["cells"], out["ratios"]
    for s in ("within", "across"):
        dots = (
            cells[("different", s)]["median_absdg"] / cells[("same", s)]["median_absdg"]
        )
        assert r[f"cond_{s}"]["est"] == pytest.approx(dots)
    assert cells[("same", "across")]["median_absdg"] == pytest.approx(4.0)  # unweighted
    assert r["study_same"]["est"] == pytest.approx(2.0)  # bin-0 pairs only: 2 / 1


def test_direction_counts_only_compared_pairs():
    """Fig. 4d: a pair without a residue passing |dk| <= 2 compares nothing, so neither it
    nor a sequence with only such pairs is counted as 'no switch'."""
    pytest.importorskip("matplotlib")
    pd = pytest.importorskip("pandas")
    np = pytest.importorskip("numpy")
    import fig4d_bound as fb

    pr = pd.DataFrame({"pid": [0, 1, 2], "sg": ["a", "a", "b"], "clu": ["a", "a", "b"]})
    res = pd.DataFrame({
        "pid": [0, 0, 1, 2],
        "gr": [0.8, 0.1, 0.8, 0.8],  # pair 0: one forward switch; pair 1, 2: none passes
        "go": [0.1, 0.1, 0.1, 0.1],
        "dk": [0, 0, 5, 5],
    })  # fmt: skip
    s = fb._seq_table(pr, res, np.array([0, 1, 2]), (res.dk <= 2).to_numpy())
    assert list(s.index) == ["a"]  # sequence b has no comparable residue
    assert s.loc["a", "npair"] == 1 and s.loc["a", "F"] == 1.0
    assert s.attrs["n_pairs_compared"] == 1


def test_resampling_units_group_test_chains():
    """Fig. 5c: one bootstrap unit per homology component, all its chains together."""
    pytest.importorskip("matplotlib")
    import supp_s10_baselines as s10

    ids, items = ["a", "b", "c", "d"], [1, 2, 3, 4]
    assert s10.unit_groups(ids, items, None) == [[1], [2], [3], [4]]
    units = {"a": "u1", "b": "u2", "c": "u1", "d": "u3"}
    assert s10.unit_groups(ids, items, units) == [[1, 3], [2], [4]]


def test_s15_splits_no_offset_by_whether_one_is_known():
    """Fig. S15a: offset_source 'none' is a zero offset (0.0, the shift read uncorrected)
    or no offset known (null: no corrected value); the panel draws them apart."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    import supp_s15_shift_companion as s15

    sh = pd.DataFrame(
        {
            "offset_source": pd.Categorical(
                ["none", "none", "lacs_only", "not_transferable", "lacs+potenci"]
            ),
            "offset_applied_ppm": [0.0, None, 0.3, None, -1.2],
        }
    )
    got = s15.source_class(sh).tolist()
    assert got == [
        "none",
        "none_unknown",
        "lacs_only",
        "not_transferable",
        "lacs+potenci",
    ]
    assert set(got) <= set(s15.SOURCES)
    assert set(s15.SOURCES) == set(s15.SRC_LABEL) == set(s15.SRC_STYLE)


def test_s6_reads_residual_offsets_from_the_unfiltered_run():
    """Fig. S6a: the Parquet nulls a residual offset that the row's tolerant record rejected
    (> 3 sigma); the unfiltered run keeps it, so the panel counts every fitted offset."""
    pytest.importorskip("matplotlib")
    pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    import supp_s6_rereferencing as s6

    from trizod.offsets import lacs_off_ppm_col, off_sigma_col

    cols = [off_sigma_col(a) for a in s6.ATOMS]
    df = pd.DataFrame(
        {
            "id": ["a", "b"],
            lacs_off_ppm_col("CA"): [0.5, 0.0],
            **{c: [0.0, 0.0] for c in cols},
        }
    )
    df.loc[0, off_sigma_col("CA")] = None  # rejected by the tolerant record
    rec = {
        "a": {**dict.fromkeys(cols, 0.0), off_sigma_col("CA"): 4.2},
        "b": {**dict.fromkeys(cols, 0.0), off_sigma_col("N"): -1.5},
    }
    out = s6.with_unfiltered_offsets(df, rec)
    assert out[off_sigma_col("CA")].tolist() == [4.2, 0.0]
    assert out[off_sigma_col("N")].tolist() == [0.0, -1.5]
    assert out[lacs_off_ppm_col("CA")].tolist() == [0.5, 0.0]  # LACS stays as released
    with pytest.raises(KeyError, match="b"):
        s6.with_unfiltered_offsets(df, {"a": rec["a"]})


def test_one_factor_table_checks_the_build(monkeypatch, tmp_path):
    """fig3_replicates.main checks the build as every generator does (style_paper.parse_args):
    a mixed build or a stale build of record stops before the analysis."""
    pytest.importorskip("matplotlib")
    import fig3_replicates as fr
    import style_paper as sp

    def stop(msg):
        def f(*a):
            raise SystemExit(msg)

        return f

    def analysis(*a, **k):
        raise AssertionError("analysis reached")

    monkeypatch.setattr(fr, "Data", analysis)
    monkeypatch.setattr(sp, "release_version", lambda: "0.4.2")
    monkeypatch.setattr(pc, "require_one_build", stop("mixed build"))
    with pytest.raises(SystemExit, match="mixed build"):
        fr.main(["--out-dir", str(tmp_path)])
    monkeypatch.setattr(pc, "require_one_build", lambda b: None)
    monkeypatch.setattr(pc, "require_current", stop("stale build of record"))
    with pytest.raises(SystemExit, match="stale"):
        fr.main(["--out-dir", str(tmp_path)])
