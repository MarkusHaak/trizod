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
  records.
"""

import json
import sys

import numpy as np
import pandas as pd
import pytest

from trizod import paths

pytest.importorskip("pyarrow")

sys.path.insert(
    0,
    str(paths.ROOT / "scripts" / "validation" / "threshold_calibration" / "framework"),
)
import compute as cp  # noqa: E402
import inputs as inp  # noqa: E402

CHAINS = [
    # id, split, sequence, cluster_repr, ph, T
    ("1_1_1_1", "train", "MKTAYIAKQR", "1_1_1_1", 7.0, 298.0),
    ("2_1_1_1", "test_trizod", "GSHMLEDPVA", None, 7.0, 298.0),
    ("3_1_1_1", "excluded", "GSHMLEDPVA", None, 7.0, 298.0),  # = the test chain
    ("4_1_1_1", "excluded", "PPGGSSEEKK", None, 7.0, 298.0),  # leakage step
    ("5_1_1_1", "redundant", "MKTAYIAKQR", "1_1_1_1", 7.0, 298.0),
    ("6_1_1_1", "excluded", "WWYYFFHHRR", None, 7.0, 298.0),  # not near test
]


@pytest.fixture
def build(tmp_path):
    rows = []
    for cid, split, seq, cl, ph, T in CHAINS:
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
    pool = {c: s for c, sp, s, *_ in CHAINS if sp != "redundant" and c != "3_1_1_1"}
    kept = {c: s for c, s in pool.items() if c not in ("2_1_1_1", "4_1_1_1")}
    for path, recs in (
        (bd / "final_dataset" / "unfiltered" / "unfiltered.fasta", pool),
        (bd / "mmseqs" / "unfiltered_no_testset.fasta", kept),
    ):
        path.write_text("".join(f">{i}\n{s}\n" for i, s in recs.items()))
    return inp.Build(rel, sc), bd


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
        "input_sha256": {"release": cp.sha256(rel), "shifts": cp.sha256(shifts)},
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
    assert cp.input_digests(a)["bmrb_snapshot"] == cp.sha256(
        snap / "BMRB_SNAPSHOT.json"
    )


def test_deposited_conditions_are_read_from_the_given_snapshot(
    build, tmp_path, monkeypatch
):
    b, _ = build
    snap = tmp_path / "snap"
    snap.mkdir()
    seen = []

    paper_snapshot = tmp_path / "paper_snapshot"

    class SP:
        RAW_BMRB = paper_snapshot

    class RS:
        sp = SP

        @staticmethod
        def chain_deposited(entry_ids, st_ids):
            seen.append(SP.RAW_BMRB)
            return [{"ph": True, "temperature": e != "6"} for e in entry_ids]

    class FR:
        rs = RS

    monkeypatch.setattr(cp, "_fig3_replicates", lambda: FR)
    dep = cp.deposited_ph_t(b, snap)
    assert seen == [snap]
    assert SP.RAW_BMRB is paper_snapshot  # restored
    assert dep == frozenset(set(b.rel.id) - {"6_1_1_1"})
    with pytest.raises(SystemExit, match="--bmrb-dir"):
        cp.deposited_ph_t(b, tmp_path / "missing")
