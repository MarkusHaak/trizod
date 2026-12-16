"""The release Parquet states its own identity (release audit 2026-11-17, D14,
F32, G38 and B4): version, licences, code commit, BMRB snapshot, test-set name,
the G-score cuts with their rule and the k >= 10 note, and the threshold
framework's calibration summary. Every key is checked on the pure-Python
metadata builder, and once through a real Parquet."""

import json
import os
from pathlib import Path

import pytest

from trizod.dataset import release_info as ri

from ._release_fixtures import (
    BUILD_COMMIT,
    FRAMEWORK_COMMIT,
    build_release_parquet,
    load_builder,
    write_bundle,
    write_results,
    write_snapshot,
)

builder = load_builder()
#: The threshold-framework run of 2026-11-17, under ``$TRIZOD_DATA_ROOT`` (a
#: checkout holding data/; a worktree has none) or this repository.
REAL_FRAMEWORK = (
    Path(os.environ.get("TRIZOD_DATA_ROOT") or Path(__file__).resolve().parents[1])
    / "data"
    / "interim"
    / "threshold-framework-2026-11-17"
)


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp("release")
    bundle = write_bundle(root / "bundle")
    snapshot = write_snapshot(root / "bmrb")
    results = write_results(root / "framework")
    cols = builder.collect_columns(bundle)
    meta = builder.table_metadata(
        cols,
        snapshot=ri.snapshot_block(snapshot),
        calibration=ri.read_calibration(results, FRAMEWORK_COMMIT),
        commit=BUILD_COMMIT,
    )
    return {
        "root": root,
        "bundle": bundle,
        "snapshot": snapshot,
        "results": results,
        "meta": {k.decode(): v.decode() for k, v in meta.items()},
    }


def _json(meta, key):
    return json.loads(meta[key])


def test_version_and_licences_are_stated(release):
    meta = release["meta"]
    assert meta["dataset_version"] == ri.DATASET_VERSION
    assert meta["data_license"] == "CC-BY-4.0"
    assert meta["code_license"] == "MIT"
    assert "CC BY 4.0" in meta["license"] and "MIT" in meta["license"]
    assert "BMRB" in meta["license"] and "No BMRB licence is claimed" in meta["license"]


def test_code_commit_is_the_full_hash_with_its_dirty_flag(release):
    commit = _json(release["meta"], "code_commit")
    assert commit["commit"] == "c" * 40
    assert commit["dirty"] is False
    assert commit["pipeline_version"].startswith("trizod-")
    assert commit["repository"] == ri.REPOSITORY


def test_snapshot_name_count_and_entry_list_hash(release):
    snap = _json(release["meta"], "bmrb_snapshot")
    assert snap["name"] == release["snapshot"].name
    assert snap["n_entries"] == 3
    assert snap["entry_list_sha256"] == "a" * 64
    assert snap["retrieved"] == "2026-11-11T12:46:31Z"


def test_test_set_is_named_with_its_size(release):
    ts = _json(release["meta"], "test_set")
    assert ts["name"] == ri.TEST_SET_NAME == "TriZOD test set"
    assert ts["n_chains"] == 2
    assert ts["short_name"] == ri.testset_short_name(2) == "TriZOD2"
    assert ts["label"] == "TriZOD test set (TriZOD2)"
    assert ts["unchanged_since"] == ri.TEST_SET_SINCE
    assert ts["resampling_unit"] == "test_component"
    assert ts["n_chezod117"] == 1
    assert "stated in the CHANGELOG" in ts["policy"]
    assert not any("retire" in key for key in ts)


def test_cut_block_states_the_three_cuts_and_the_rule(release):
    cuts = _json(release["meta"], "cuts")
    assert cuts["values"] == [0.15, 0.35, 0.70]
    assert cuts["ordered"] == "G < 0.15"
    assert cuts["disordered"] == "G >= 0.35"
    assert cuts["confidently_disordered"] == "G >= 0.70"
    assert "disordered iff G >= t" in cuts["rule"]
    assert "ordered iff G < 0.15" in cuts["rule"]
    assert "k >= 10" in cuts["k_note"]
    assert "never appear as label columns" in cuts["label"]
    assert release["meta"]["cut_rule"] == ri.CUT_RULE
    assert "k >= 10" in release["meta"]["k_reliability_note"]


def test_calibration_summary_is_recorded(release):
    cal = _json(release["meta"], "calibration")
    assert cal["prevalence"] == {"value": 0.186, "ci95": [0.141, 0.244]}
    lr = cal["likelihood_ratio_at_cuts"]
    assert lr["0.15"] == {"value": 0.56, "ci95": [0.32, 0.83]}
    assert lr["0.35"]["value"] == 5.2
    assert lr["0.70"]["ci95"] == [23.2, 157.6]
    assert cal["framework_commit"] == FRAMEWORK_COMMIT
    assert cal["results_json_sha256"] == ri.sha256_file(
        release["results"] / "results.json"
    )
    assert cal["rule"] == "disordered iff G >= t"
    assert cal["input_parquet_sha256"] == "e" * 64
    assert set(cal["prevalence_by_split"]) == {"train", "test_trizod", "test_chezod117"}
    assert cal["prevalence_by_split"]["test_trizod"]["pi"]["value"] == 0.15
    assert cal["replicate_agreement_by_k"]["k >= 10"]["kappa_binary"]["value"] == 0.94
    # the fit chains near a test chain (framework: Build.set_near_test)
    assert cal["calibration_set"] == {
        "tier": "strict",
        "chains": 30,
        "fit_chains": 25,
        "held_out_chains": 5,
        "fit_chains_near_test": 2,
    }


def test_column_dictionary_is_pointed_to(release):
    assert "columns.md" in release["meta"]["column_dictionary"]


def test_mask_semantics_is_the_finite_g_rule_not_k(release):
    mask = release["meta"]["mask_semantics"]
    assert "finite" in mask
    assert "k == 0" not in mask
    assert "999" in mask


def test_null_semantics_covers_the_test_component(release):
    null = release["meta"]["null_semantics"]
    assert "test_component for every row but test_trizod" in null
    assert "label_tier" not in null and "quality" not in null


def test_missing_snapshot_and_calibration_are_recorded_as_such(release):
    cols = builder.collect_columns(release["bundle"])
    meta = builder.table_metadata(cols, commit=BUILD_COMMIT)
    assert meta[b"calibration"].startswith(b"not recorded")
    assert meta[b"bmrb_snapshot"].startswith(b"not recorded")


def test_read_calibration_rejects_other_cuts(tmp_path):
    results = write_results(tmp_path / "fw", cuts=(0.15, 0.40, 0.70))
    with pytest.raises(ValueError, match="calibrated cuts"):
        ri.read_calibration(results, FRAMEWORK_COMMIT)


def test_framework_commit_defaults_to_the_framework_directory(tmp_path):
    results = write_results(tmp_path / "fw")
    cal = ri.read_calibration(results)
    commit = cal["framework_commit"]
    assert commit is None or len(commit["commit"]) == 40


@pytest.mark.skipif(
    not (REAL_FRAMEWORK / "results.json").is_file(),
    reason="threshold-framework output of 2026-11-17 not on this machine",
)
def test_read_calibration_on_the_real_framework_run():
    cal = ri.read_calibration(REAL_FRAMEWORK, FRAMEWORK_COMMIT)
    assert cal["prevalence"] == {"value": 0.186, "ci95": [0.1414, 0.244]}
    lr = cal["likelihood_ratio_at_cuts"]
    assert lr["0.15"]["value"] == pytest.approx(0.5645)
    assert lr["0.35"]["value"] == pytest.approx(5.1981)
    assert lr["0.70"]["value"] == pytest.approx(36.6919)
    assert cal["prevalence_by_split"]["test_trizod"]["pi"]["value"] == 0.1534
    reps = cal["replicate_agreement_by_k"]
    assert reps["k >= 10"]["kappa_binary"]["value"] == pytest.approx(0.9419, abs=1e-4)
    assert reps["k < 10"]["kappa_binary"]["value"] == pytest.approx(0.8028, abs=1e-4)


def test_metadata_round_trips_through_the_parquet(release):
    pq = pytest.importorskip("pyarrow.parquet")
    out = build_release_parquet(
        release["bundle"],
        release["root"] / "trizod_dataset.parquet",
        snapshot_dir=release["snapshot"],
        results_dir=release["results"],
    )
    meta = {k.decode(): v.decode() for k, v in pq.read_schema(out).metadata.items()}
    for key in (
        "dataset_version",
        "license",
        "data_license",
        "code_license",
        "code_commit",
        "scoring_commit",
        "bmrb_snapshot",
        "test_set",
        "cuts",
        "cut_rule",
        "k_reliability_note",
        "calibration",
        "column_dictionary",
    ):
        assert key in meta, key
    assert json.loads(meta["test_set"])["n_chains"] == 2
    assert json.loads(meta["calibration"])["prevalence"]["value"] == 0.186


# --------------------------------------------------------------------------- #
# release audit 2026-11-17b: provenance and semantics keys (items 5 and 6)
# --------------------------------------------------------------------------- #


def test_scoring_commit_is_recorded_apart_from_the_build_commit(release):
    """The commit that scored the entries is not the commit that built the
    Parquet (G35); the dataset-chain commit is a key of its own."""
    cols = builder.collect_columns(release["bundle"])
    scoring = ri.scoring_block("trizod-bb177b2")
    chain = ri.chain_block("trizod-cccccc")
    meta = builder.table_metadata(
        cols, commit=BUILD_COMMIT, scoring=scoring, chain=chain
    )
    got = json.loads(meta[b"scoring_commit"])
    assert got["pipeline_version"] == "trizod-bb177b2"
    assert got["commit"].startswith("bb177b2")
    assert got["scope"] == ri.SCORING_SCOPE and "scored" in got["scope"]
    got = json.loads(meta[b"dataset_chain_commit"])
    assert got["pipeline_version"] == "trizod-cccccc"
    assert got["scope"] == ri.CHAIN_SCOPE
    assert "built this file" in _json(release["meta"], "code_commit")["scope"]


def test_the_build_reads_both_commits_from_the_bundle(tmp_path):
    """Default: the scoring commit is the bundle's scoring stamp, the chain
    commit its pipeline_version; finalize compares the same two keys."""
    pq = pytest.importorskip("pyarrow.parquet")
    from trizod.dataset import finalize

    bundle = write_bundle(tmp_path / "bundle")
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    manifest["scoring"] = {"pipeline_version": "trizod-bb177b2", "tiers": {}}
    (bundle / "MANIFEST.json").write_text(json.dumps(manifest))
    out = build_release_parquet(bundle, tmp_path / "t.parquet")
    meta = {k.decode(): v.decode() for k, v in pq.read_schema(out).metadata.items()}
    assert _json(meta, "scoring_commit")["pipeline_version"] == "trizod-bb177b2"
    assert _json(meta, "dataset_chain_commit")["pipeline_version"] == "trizod-cccccc"
    assert {"scoring_commit", "dataset_chain_commit"} <= set(
        finalize.SHARED_RELEASE_KEYS
    )


def test_a_bundle_without_a_scoring_stamp_records_no_scoring_commit(tmp_path):
    """Bundles before v0.4.3 name only the chain commit; it is not assumed to
    have scored the entries."""
    bundle = write_bundle(tmp_path / "bundle")
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    del manifest["scoring"]
    (bundle / "MANIFEST.json").write_text(json.dumps(manifest))
    keys = builder.release_keys(
        commit=BUILD_COMMIT,
        scoring=ri.scoring_block(ri.bundle_scoring_version(bundle)),
        chain=ri.chain_block(ri.bundle_pipeline_version(bundle)),
    )
    assert keys["scoring_commit"].startswith("not recorded")
    assert json.loads(keys["dataset_chain_commit"])["pipeline_version"] == (
        "trizod-cccccc"
    )


def test_scoring_block_without_a_known_commit_keeps_the_label():
    block = ri.scoring_block("trizod-0000000-dirty")
    assert block["commit"] == "0000000" and block["dirty"] is True
    assert ri.scoring_block(None)["commit"] is None


def test_the_calibration_input_is_recorded_without_a_machine_path(tmp_path):
    results = write_results(tmp_path / "fw", release=tmp_path / "x" / "in.parquet")
    cal = ri.read_calibration(results, FRAMEWORK_COMMIT)
    assert cal["input_parquet"] == "in.parquet"
    assert ri.portable_path("/a/b/c.parquet", [Path("/a")]) == "b/c.parquet"
    assert (
        ri.portable_path("/a/b/c.parquet", [(Path("/a"), "<x>/")]) == "<x>/b/c.parquet"
    )
    assert ri.portable_path("rel/c.parquet") == "rel/c.parquet"


def test_flag_semantics_state_their_nulls_from_the_data(release):
    meta = release["meta"]
    for key in (
        "membrane_mimetic_sample_semantics",
        "temperature_placeholder_semantics",
        "conditions_imputed_semantics",
    ):
        assert "predates" not in meta[key], key
        assert meta[key].endswith("Never null in this release"), key
    # the derived flags left the release (v0.4.1): the pressure rule is stated
    # on pressure_bar itself
    assert "high_pressure_semantics" not in meta and "label_tier_semantics" not in meta
    pb = meta["pressure_bar_semantics"]
    assert "unit is missing" in pb and ">= 400" in pb and "ambient" in pb
    assert "scores.json" not in meta["mask_semantics"]


def test_no_retired_split_or_column_reaches_the_file(release):
    """Dataset release 0.4.1: the test set is a fixed list, no chain is set
    aside, so the Parquet has no ``test_retired`` split, no ``retired_reason``
    column and no ``test_retired_semantics`` metadata."""
    assert "retired_reason" not in [c.name for c in builder.COLUMNS]
    assert "retired_reason" not in builder.COLUMN_DOCS
    cols = builder.collect_columns(release["bundle"])
    assert "retired_reason" not in cols
    assert set(cols["split"]) <= set(release["meta"]["split_values"].split(","))
    assert "test_retired" not in release["meta"]["split_values"]
    assert "test_retired_semantics" not in release["meta"]


def test_offset_documentation_states_zero_and_null(release):
    doc = release["meta"]["offset_columns"]
    assert "all three of its columns read 0.0" in doc
    assert "lacs_off_A_ppm is never null" in doc
    assert "rejected atom type A by --max-offset" in doc
    assert "never a zero" not in doc


def test_sort_order_names_the_entries_crossing_a_row_group():
    cols = {
        "entry_id": ["1", "1", "2", "2", "3"],
        "id": ["1_1", "1_2", "2_1", "2_2", "3_1"],
    }
    assert builder.straddling_entries(cols, 3) == ["2"]
    assert builder.straddling_entries(cols, 2) == []
    doc = builder.sort_order_doc(3, ["2"])
    assert "except the 1 entries whose rows cross a group boundary (2)" in doc
    assert "touches one row group (no entry" in builder.sort_order_doc(2, [])


def test_ph_documentation_states_the_pd_conversion():
    from trizod.bmrb.bmrb import PD_TO_PH_STAR_OFFSET

    ph = builder.COLUMN_DOCS["ph"].meaning
    assert "pH* (meter) reading is used as is" in ph
    assert f"pD − {PD_TO_PH_STAR_OFFSET:g}" in ph
    assert "read as deposited" not in ph


def test_the_unit_error_is_computed_from_the_release():
    """No typed bound: the largest |off_sigma * (REFINED_WEIGHTS - 1)| of the
    release, with the chain and atom it comes from (review 2026-12, bug34)."""
    from trizod.constants import REFINED_WEIGHTS
    from trizod.offsets import off_sigma_col

    cols = {"id": ["a_1_1_1", "b_1_1_1"]}
    for atom in builder.BACKBONE:
        cols[off_sigma_col(atom)] = [0.5, None]
    cols[off_sigma_col("N")] = [-243.01, 1.0]
    bound = builder.unit_error_of(cols)
    assert bound["id"] == "a_1_1_1" and bound["atom"] == "N"
    assert bound["ppm"] == pytest.approx(243.01 * (1 - REFINED_WEIGHTS["N"]))
    doc = builder.offset_columns_doc(bound)
    assert f"up to {bound['ppm']:.1f} ppm in this release (a_1_1_1, N)" in doc
    assert "21.2" not in doc
    # no offset at all: the text names the mistake without a size
    none = {"id": ["x"], **{off_sigma_col(a): [None] for a in builder.BACKBONE}}
    assert builder.unit_error_of(none) is None
    assert "TOGETHER IS a unit error." in builder.offset_columns_doc(None)
