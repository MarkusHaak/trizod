"""Inputs and reruns of the threshold framework
(``scripts/validation/threshold_calibration/framework/{inputs,compute}.py``).

On a synthetic release and build:

* chains identical to a test chain, or removed by the leakage step, leave the
  held-out fit side only; the calibration fit keeps them (bug126);
* a 600.13 MHz hetNOE list is not high field (bug125);
* replicate pairs need deposited conditions on both chains (bug123);
* ``--replicates-from`` stops clearly on a core-only run and reads the shift
  table the run recorded unless ``--shifts`` names another (bug130);
* a build dir without the leakage FASTA files stops with a message naming
  ``--build-dir``; ``--build-dir`` has its own environment variable, not
  ``TRIZOD_BUILD_DIR`` of the paper configuration;
* the replicate validation reads the deposited conditions from the snapshot
  of ``--bmrb-dir`` (default: the build's data root), which results.json
  records; a missing snapshot stops the run before the calibration;
* replicate pairs at the edge of the same-condition rule (pH 6.8 vs 6.6 as
  float32) count, as in the paper's figures;
* the chains of trizod/dataset/data/excluded_chains.tsv leave every analysis
  set, in a step of their own;
* disprot_tiers.py takes its input defaults from compute.py, the label files
  from trizod.dataset.release_info;
* the data root is ``TRIZOD_DATA_ROOT``, else ``TRIZOD_ROOT``.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from trizod import paths
from trizod.dataset import release_info as ri

pytest.importorskip("pyarrow")

sys.path.insert(
    0,
    str(paths.ROOT / "scripts" / "validation" / "threshold_calibration" / "framework"),
)
import compute as cp  # noqa: E402
import inputs as inp  # noqa: E402

sys.path.insert(0, str(paths.ROOT / "scripts" / "validation" / "threshold_calibration"))
import _common  # noqa: E402
import disprot_tiers as dt  # noqa: E402

CHAINS = [
    # id, split, sequence, cluster_repr, ph, T
    ("1_1_1_1", "train", "MKTAYIAKQR", "1_1_1_1", 7.0, 298.0),
    ("2_1_1_1", "test_trizod", "GSHMLEDPVA", None, 7.0, 298.0),
    ("3_1_1_1", "excluded", "GSHMLEDPVA", None, 7.0, 298.0),  # = the test chain
    ("4_1_1_1", "excluded", "PPGGSSEEKK", None, 7.0, 298.0),  # leakage step
    ("5_1_1_1", "redundant", "MKTAYIAKQR", "1_1_1_1", 7.0, 298.0),
    ("6_1_1_1", "excluded", "WWYYFFHHRR", None, 7.0, 298.0),  # not near test
]


def _make_build(tmp_path, chains=CHAINS):
    rows = []
    for cid, split, seq, cl, ph, T in chains:
        n = len(seq)
        rows.append(
            {
                "id": cid,
                "entry_id": cid.split("_")[0],
                "st_id": "1",
                "sequence": seq,
                "split": split,
                "cluster_repr": cl,
                "gscores": list(np.linspace(0.05, 0.95, n)),
                "mask": [True] * n,
                "k": [12] * n,
                "ph": ph,
                "temperature": T,
                "is_bound": False,
                "physical_state": "native",
                "cosolvent_evidence": False,
                "sample_state_evidence": "solution",
                "membrane_mimetic": None,
                "n_scored": n,
            }
        )
    rel = tmp_path / "rel.parquet"
    pd.DataFrame(rows).to_parquet(rel)
    sc = tmp_path / "scored"
    for t in inp.TIERS:
        (sc / t).mkdir(parents=True)
        with open(sc / t / "scores.json", "w") as fh:
            for r in rows:
                fh.write(json.dumps({"ID": r["id"], "gscores": r["gscores"]}) + "\n")
    bd = tmp_path / "build"
    (bd / "final_dataset" / "unfiltered").mkdir(parents=True)
    (bd / "mmseqs").mkdir(parents=True)
    pool = {c: s for c, sp, s, *_ in chains if sp != "redundant" and c != "3_1_1_1"}
    kept = {c: s for c, s in pool.items() if c not in ("2_1_1_1", "4_1_1_1")}
    for path, recs in (
        (bd / "final_dataset" / "unfiltered" / "unfiltered.fasta", pool),
        (bd / "mmseqs" / "unfiltered_no_testset.fasta", kept),
    ):
        path.write_text("".join(f">{i}\n{s}\n" for i, s in recs.items()))
    return inp.Build(rel, sc), bd


@pytest.fixture
def build(tmp_path):
    return _make_build(tmp_path)


def _no_xray():
    return pd.DataFrame(columns=["id", "set", "idx", "y", "G", "k", "ckey"])


def test_near_test_chains_leave_only_the_heldout_fit_side(build):
    b, bd = build
    info = b.set_near_test(bd)
    assert b.near_test == {"3_1_1_1", "4_1_1_1"}
    assert info["near_test_identical_to_test"] == 1
    noe = pd.DataFrame(
        {
            "id": list(b.G),
            "idx": 0,
            "val": 0.3,
            "field": 600.13,
            "G": 0.1,
            "k": 12.0,
            "ckey": [b.key[c] for c in b.G],
        }
    )
    _, meta = inp.components(b, set(b.G), _no_xray(), noe, "fit")
    assert meta["C"]["chains"] == 5  # the calibration fit keeps them
    _, meta = inp.components(
        b, set(b.G), _no_xray(), noe, "fit", exclude_near_test=True
    )
    assert meta["C"]["chains"] == 3
    assert meta["PI"]["chains"] == 3
    _, meta = inp.components(b, set(b.G), _no_xray(), noe, "test")
    assert meta["C"]["chains"] == 1


def test_600_13_mhz_is_not_high_field(build):
    b, _ = build
    noe = pd.DataFrame(
        {
            "id": ["1_1_1_1", "5_1_1_1"],
            "idx": 0,
            "val": [0.55, 0.55],
            "field": [600.13, 800.0],
            "G": 0.1,
            "k": 12.0,
            "ckey": ["a", "b"],
        }
    )
    _, meta = inp.components(b, set(b.G), _no_xray(), noe, "fit")
    assert meta["C_field"]["residues_above_split"] == 1
    assert meta["C_field"]["positives"] == 1  # 0.55 < 0.6 only at 800 MHz


def test_replicate_pairs_need_deposited_conditions(build):
    b, _ = build
    both = {"1_1_1_1", "5_1_1_1"}
    _, n = cp.replicate_groups(b, both, frozenset(both))
    assert n == 1
    _, n = cp.replicate_groups(b, both, frozenset({"1_1_1_1"}))
    assert n == 0


def test_replicate_pairs_at_the_edge_of_same_conditions_count(build):
    b, _ = build
    both = {"1_1_1_1", "5_1_1_1"}
    # float32 as in the release: 6.8000002 - 6.5999999 > 0.2 unrounded
    ph = {"1_1_1_1": 6.8, "5_1_1_1": 6.6}
    b.rel["ph"] = np.array([ph.get(c, 7.0) for c in b.rel.id], np.float32)
    b.rel["temperature"] = np.array(
        [300.0 if c == "5_1_1_1" else 298.0 for c in b.rel.id], np.float32
    )
    _, n = cp.replicate_groups(b, both, frozenset(both))
    assert n == 1
    b.rel["temperature"] = np.array(
        [300.5 if c == "5_1_1_1" else 298.0 for c in b.rel.id], np.float32
    )
    _, n = cp.replicate_groups(b, both, frozenset(both))
    assert n == 0


def test_hand_excluded_chains_leave_every_analysis_set(tmp_path):
    chains = [*CHAINS, ("5179_1_1_1", "excluded", "ACDEFGHIKL", None, 7.0, 298.0)]
    b, _ = _make_build(tmp_path, chains)
    ids, steps = inp.base_filter(b, exclude_membrane=False)
    assert "5179_1_1_1" not in ids and "1_1_1_1" in ids
    S, acc = inp.define_set(b, inp.TIERS, False)
    assert "5179_1_1_1" not in S
    step = next(r for r in acc if r["step"] == "not excluded: wrong_shifts")
    assert step["removed"] == 1


def test_a_missing_snapshot_stops_before_the_calibration(build, tmp_path, monkeypatch):
    _, bd = build
    empty = pd.DataFrame(columns=["id", "set", "idx", "y", "G", "k", "ckey"])
    monkeypatch.setattr(inp, "join_xray", lambda *a: (empty, {}))
    monkeypatch.setattr(inp, "join_hetnoe", lambda *a: (empty, {}))

    def calibrate(*_a, **_k):
        raise AssertionError("calibrated before the snapshot was checked")

    monkeypatch.setattr(cp, "calibrate", calibrate)
    with pytest.raises(SystemExit, match="--bmrb-dir"):
        cp.main(
            [
                "--scored-dir", str(tmp_path / "scored"),
                "--release", str(tmp_path / "rel.parquet"),
                "--build-dir", str(bd),
                "--bmrb-dir", str(tmp_path / "missing"),
                "--out", str(tmp_path / "o"),
            ]
        )  # fmt: skip


def test_disprot_tiers_takes_the_framework_input_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path))
    for v in (
        "TRIZOD_SCORED_DIR",
        "TRIZOD_RELEASE_PARQUET",
        "TRIZOD_XRAY_LABELS",
        "TRIZOD_XRAY_CHAINS",
        "TRIZOD_HETNOE_LABELS",
    ):
        monkeypatch.delenv(v, raising=False)
    a = dt.parse_args(["--out", str(tmp_path / "d")])
    f = cp.parse_args(["--out", str(tmp_path / "f")])
    keys = ("scored_dir", "release", "xray_labels", "xray_chains", "hetnoe_labels")
    assert {k: getattr(a, k) for k in keys} == {k: getattr(f, k) for k in keys}
    assert a.xray_labels == tmp_path / ri.XRAY_LABELS
    assert a.hetnoe_labels == tmp_path / ri.HETNOE_LABELS


def test_the_data_root_is_trizod_data_root_else_trizod_root(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.DATA_ROOT_ENV, str(tmp_path / "a"))
    monkeypatch.setenv("TRIZOD_ROOT", str(tmp_path / "b"))
    assert _common.data_root() == tmp_path / "a"
    monkeypatch.delenv(paths.DATA_ROOT_ENV)
    assert _common.data_root() == tmp_path / "b"


def _recorded_run(tmp_path, core_only=False):
    src = tmp_path / "run"
    src.mkdir()
    rel = tmp_path / "rel.parquet"
    shifts = tmp_path / "custom_shifts.parquet"
    if not shifts.exists():
        shifts.write_text("x")
    results = {
        "settings": {
            "tier": "strict",
            "nboot": 2,
            "seed": 1,
            "exclude_membrane_mimetic": False,
            "chain_ids": None,
            "base_filter": True,
        },
        "inputs": {
            "scored_dir": str(tmp_path / "scored"),
            "release": str(rel),
            "xray_labels": str(tmp_path / "x.parquet"),
            "xray_chains": str(tmp_path / "xc.parquet"),
            "hetnoe_labels": str(tmp_path / "n.parquet"),
            "shifts": str(shifts),
        },
        "input_sha256": {
            "release": cp.optional_sha256(rel),
            "shifts": cp.optional_sha256(shifts),
        },
    }
    if not core_only:
        results["k_check"] = {"tier": "moderate"}
    (src / "results.json").write_text(json.dumps(results))
    return src


def _args(src, tmp_path, *extra):
    return cp.parse_args(
        [
            "--replicates-from",
            str(src),
            "--out",
            str(tmp_path / "o"),
            "--scored-dir",
            str(tmp_path / "scored"),
            *extra,
        ]
    )


def test_replicates_from_a_core_only_run_stops_clearly(tmp_path, build):
    src = _recorded_run(tmp_path, core_only=True)
    with pytest.raises(SystemExit, match="core-only"):
        cp.replicates_only(_args(src, tmp_path))


def test_replicates_from_reads_the_recorded_shifts_unless_overridden(
    tmp_path, build, monkeypatch
):
    src = _recorded_run(tmp_path)

    class Stop(Exception):
        pass

    def stop(*_args, **_kwargs):
        raise Stop()

    monkeypatch.setattr(inp, "Build", stop)
    monkeypatch.delenv("TRIZOD_SHIFTS_PARQUET", raising=False)
    # no --shifts: the run's recorded shift table is used, and its digest matches
    a = _args(src, tmp_path)
    a.shifts_given = False
    with pytest.raises(Stop):
        cp.replicates_only(a)
    assert a.shifts == tmp_path / "custom_shifts.parquet"
    # another --shifts file is accepted
    other = tmp_path / "newer.parquet"
    other.write_text("y")
    a = _args(src, tmp_path, "--shifts", str(other))
    with pytest.raises(Stop):
        cp.replicates_only(a)
    assert a.shifts == other


def test_build_reads_g_at_its_scored_precision(tmp_path):
    g = np.array([0.35, 0.70, 0.15, 0.1234, np.nan], np.float32)
    row = {
        "id": "1_1_1_1", "entry_id": "1", "st_id": "1", "sequence": "ACDEF",
        "split": "train", "cluster_repr": "1_1_1_1", "gscores": g,
        "mask": [True, True, True, True, False], "k": [12] * 5, "ph": 7.0,
        "temperature": 298.0, "is_bound": False, "physical_state": "native",
        "cosolvent_evidence": False, "sample_state_evidence": "solution",
        "membrane_mimetic": None, "n_scored": 4,
    }  # fmt: skip
    rel = tmp_path / "rel.parquet"
    pd.DataFrame([row]).to_parquet(rel)
    import pyarrow.parquet as pq

    assert str(pq.read_schema(rel).field("gscores").type) == "list<element: float>"
    sc = tmp_path / "scored"
    for t in inp.TIERS:
        (sc / t).mkdir(parents=True)
        rec = {"ID": "1_1_1_1", "gscores": [0.35, 0.7, 0.15, 0.1234, None]}
        (sc / t / "scores.json").write_text(json.dumps(rec) + "\n")
    b = inp.Build(rel, sc)
    G = b.G["1_1_1_1"]
    assert G.dtype == np.float64
    assert G[:4].tolist() == [0.35, 0.7, 0.15, 0.1234]
    assert np.isnan(G[4])
    assert (G[:2] >= [0.35, 0.70]).all()
    assert b.tier_check["chains_G_differs_from_strictest_record"] == 0


def test_a_build_dir_without_the_leakage_fasta_stops_clearly(build, tmp_path):
    b, _ = build
    with pytest.raises(SystemExit, match="--build-dir") as e:
        b.set_near_test(tmp_path / "elsewhere")
    assert "unfiltered.fasta" in str(e.value)


def _parse(tmp_path, *extra):
    sc = tmp_path / "root" / "data" / "interim" / "scored"
    return cp.parse_args(
        ["--scored-dir", str(sc), "--out", str(tmp_path / "o"), *extra]
    )


def test_build_dir_has_its_own_environment_variable(tmp_path, monkeypatch):
    for v in ("TRIZOD_THRESHOLD_BUILD_DIR", "TRIZOD_BUILD_DIR"):
        monkeypatch.delenv(v, raising=False)
    sc = tmp_path / "root" / "data" / "interim" / "scored"
    # TRIZOD_BUILD_DIR belongs to the paper configuration (four variables
    # together): the framework ignores it
    monkeypatch.setenv("TRIZOD_BUILD_DIR", str(tmp_path / "other"))
    assert _parse(tmp_path).build_dir == sc.parent / "build"
    monkeypatch.setenv("TRIZOD_THRESHOLD_BUILD_DIR", str(tmp_path / "wd"))
    assert _parse(tmp_path).build_dir == tmp_path / "wd"
    assert _parse(tmp_path, "--build-dir", str(tmp_path / "x")).build_dir == (
        tmp_path / "x"
    )


def test_the_snapshot_defaults_to_the_build_data_root_and_is_recorded(
    tmp_path, monkeypatch
):
    monkeypatch.delenv("TRIZOD_THRESHOLD_BMRB_DIR", raising=False)
    a = _parse(tmp_path)
    assert a.bmrb_dir == tmp_path / "root" / "data" / "raw" / "bmrb_entries"
    snap = tmp_path / "bmrb_entries_2030-01-01"
    snap.mkdir()
    (snap / "BMRB_SNAPSHOT.json").write_text("{}\n")
    a = _parse(tmp_path, "--bmrb-dir", str(snap))
    assert a.bmrb_dir == snap
    assert cp.input_digests(a)["bmrb_snapshot"] == cp.optional_sha256(
        snap / "BMRB_SNAPSHOT.json"
    )


def test_deposited_conditions_are_read_from_the_given_snapshot(
    build, tmp_path, monkeypatch
):
    b, _ = build
    snap = tmp_path / "snap"
    snap.mkdir()
    seen = []

    class RS:
        @staticmethod
        def chain_deposited(entry_ids, st_ids, raw_dir=None):
            seen.append(raw_dir)
            return [{"ph": True, "temperature": e != "6"} for e in entry_ids]

    class FR:
        rs = RS

    monkeypatch.setattr(cp, "_fig3_replicates", lambda: FR)
    dep = cp.deposited_ph_t(b, snap)
    assert seen == [snap]
    assert dep == frozenset(set(b.rel.id) - {"6_1_1_1"})
    with pytest.raises(SystemExit, match="--bmrb-dir"):
        cp.deposited_ph_t(b, tmp_path / "missing")
