"""``trizod dataset finalize`` assembles the deposit -- tested end to end on a
synthetic bundle, with the real docs templates and repository metadata."""

import copy
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest

from trizod.dataset import finalize
from trizod.dataset import release_info as ri
from trizod.dataset import shared_constructs as sc

from ._release_fixtures import (
    CHAINS,
    UNIPROT_MANIFEST,
    _seq,
    build_release_parquet,
    scored_dir,
    write_bundle,
    write_results,
    write_shifts,
    write_snapshot,
)

pytest.importorskip("pyarrow")

#: What is uploaded: the two tables (test sets included) and the documents flat,
#: the build record in one archive (Zenodo has no folders).
EXPECTED_FILES = {
    "trizod_dataset.parquet",
    "trizod_shifts.parquet",
    "README.md",
    "columns.md",
    "datasheet.md",
    "CHANGELOG.md",
    "known_issues.tsv",
    "LICENSE.md",
    "croissant.json",
    "SHA256SUMS",
    ri.PROVENANCE_ARCHIVE,
}
EXPECTED_MEMBERS = {
    ri.PROVENANCE_ARCHIVE: {
        "provenance/MANIFEST.json",
        "provenance/test_set/TriZOD_test_set_labels.tsv",
        "provenance/test_set/CheZOD117_original_sequences.fasta",
        "provenance/bmrb_files.sha256",
        "provenance/class_balance.tsv",
        "provenance/crosswalk/test_set_crosswalk.tsv",
        "provenance/crosswalk/test_set_crosswalk.json",
        "provenance/crosswalk/test_set_overlap.tsv",
        "provenance/test_training_shared_accessions.tsv",
        "provenance/shared_construct_review.tsv",
        "provenance/test_residual_similarity.tsv",
        "provenance/VALIDATION.json",
        "provenance/VALIDATION.md",
    },
}


#: The CheZOD overlap flags of the synthetic release (one CheZOD1325 overlap).
OVERLAPS = {"chezod117": set(), "chezod1325": {"2001_1_1_1"}, "chezod1174": set()}


def _overlaps() -> dict:
    return copy.deepcopy(OVERLAPS)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("inputs")
    bundle = write_bundle(root / "bundle")
    snapshot = write_snapshot(root / "bmrb_entries_2026-11-01", day="2026-11-01")
    results = write_results(root / "framework")
    parquet = build_release_parquet(
        bundle,
        root / "trizod_dataset.parquet",
        snapshot_dir=snapshot,
        results_dir=results,
        overlaps=_overlaps(),
    )
    shifts = write_shifts(root / "trizod_shifts.parquet")
    earlier = root / "earlier.fasta"
    # an earlier test set: one sequence still in the test set, one now training
    earlier.write_text(
        f">old1\n{_seq(2001)}\n>old2\n{_seq(1003)}\n>old3\nMMMMMMMMMMMM\n"
    )
    reviewed = root / "reviewed.tsv"
    reviewed.write_text(
        "chain_id\tissue\tevidence\n2001_1_1_1\treviewed_issue\ta reviewed note\n"
    )
    validation = root / "VALIDATION.json"
    validation.write_text('{"audit": "synthetic"}\n')
    # the committed shared-construct review names real chains; a synthetic
    # release gets an empty review (header only)
    construct_review = root / "shared_construct_review.tsv"
    construct_review.write_text("\t".join(sc.REVIEW_COLUMNS) + "\n")
    return {
        "root": root,
        "bundle": bundle,
        "snapshot": snapshot,
        "results": results,
        "parquet": parquet,
        "shifts": shifts,
        "reviewed": reviewed,
        "validation": validation,
        "construct_review": construct_review,
        "specs": [("v0.0.1_3", f"fasta:{earlier}", "an earlier release")],
    }


def _assemble(inputs, out, *, parquet=None, bundle=None, **kw):
    """``finalize.assemble`` on the synthetic inputs; any of them replaced by
    keyword."""
    kw.setdefault("reviewed", inputs["reviewed"])
    kw.setdefault("validation", inputs["validation"])
    kw.setdefault("construct_review", inputs["construct_review"])
    kw.setdefault("shifts", inputs["shifts"])
    kw.setdefault("bmrb_dir", inputs["snapshot"])
    kw.setdefault("crosswalk_specs", inputs["specs"])
    return finalize.assemble(
        parquet or inputs["parquet"], bundle or inputs["bundle"], out, **kw
    )


def _unpack(out, tree):
    """The uploaded files with both archives unpacked beside them."""
    if tree.exists():
        shutil.rmtree(tree)
    shutil.copytree(out, tree)
    for name in EXPECTED_MEMBERS:
        with zipfile.ZipFile(tree / name) as zf:
            zf.extractall(tree)
        (tree / name).unlink()
    return tree


@pytest.fixture(scope="module")
def release(inputs):
    """The deposit of the synthetic inputs. The real ``residual_outputs`` (the
    mmseqs searches, most of an assembly's time) runs here once; its files and
    result are recorded for :func:`fast_residual`."""
    out = inputs["root"] / "release"
    real, residual = finalize.residual_outputs, {}

    def recording(rows, prov_out, constructs):
        result = real(rows, prov_out, constructs)
        residual["result"] = copy.deepcopy(result)
        residual["files"] = {p.name: p.read_bytes() for p in prov_out.glob("*.tsv")}
        return result

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(finalize, "residual_outputs", recording)
        manifest = _assemble(inputs, out)
    tree = _unpack(out, inputs["root"] / "release_tree")
    return {"out": out, "manifest": manifest, "tree": tree, "residual": residual}


@pytest.fixture
def fast_residual(release, monkeypatch):
    """``residual_outputs`` replaced by the recorded run of the ``release``
    fixture, for tests of fields it does not touch (calibration)."""
    rec = release["residual"]

    def stub(rows, prov_out, constructs):
        prov_out.mkdir(parents=True, exist_ok=True)
        for name, data in rec["files"].items():
            (prov_out / name).write_bytes(data)
        return copy.deepcopy(rec["result"])

    monkeypatch.setattr(finalize, "residual_outputs", stub)


def _files(out):
    return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}


def test_the_upload_is_ten_flat_files_and_one_archive(release):
    out = release["out"]
    assert _files(out) == EXPECTED_FILES
    for name, members in EXPECTED_MEMBERS.items():
        with zipfile.ZipFile(out / name) as zf:
            assert set(zf.namelist()) == members, name


def test_manifest_lists_every_file_with_checksum_size_and_counts(release):
    tree, manifest = release["tree"], release["manifest"]
    listed = set(manifest["files"])
    assert listed == _files(tree) - {
        "provenance/MANIFEST.json",
        "croissant.json",
        "SHA256SUMS",
    }
    assert manifest["n_files"] == len(listed)
    assert manifest["archives"] == {ri.PROVENANCE_ARCHIVE: "provenance/"}
    for rel, entry in manifest["files"].items():
        data = (tree / rel).read_bytes()
        assert entry["sha256"] == hashlib.sha256(data).hexdigest(), rel
        assert entry["bytes"] == len(data), rel
    files = manifest["files"]
    assert files["trizod_dataset.parquet"]["n_rows"] == len(CHAINS)
    assert files["trizod_dataset.parquet"]["n_chains"] == len(CHAINS)
    assert files["trizod_shifts.parquet"]["n_rows"] == 2 * len(CHAINS)
    assert (
        files["provenance/test_set/CheZOD117_original_sequences.fasta"]["n_sequences"]
        == 1
    )
    assert files["provenance/crosswalk/test_set_crosswalk.tsv"]["n_rows"] == 4
    assert files["provenance/class_balance.tsv"]["n_rows"] == 6
    assert files["provenance/bmrb_files.sha256"]["n_files"] == 3
    assert manifest["total_bytes"] == sum(f["bytes"] for f in files.values())
    assert "except MANIFEST.json itself" in manifest["total_bytes_covers"]
    assert manifest["validation"]["file"] == "provenance/VALIDATION.json"
    assert manifest["validation"]["paths_rewritten"] is False


def test_manifest_records_the_release_identity(release, inputs):
    m = release["manifest"]
    assert m["version"] == ri.DATASET_VERSION
    assert m["license"]["data"] == "CC-BY-4.0" and m["license"]["code"] == "MIT"
    assert m["test_set"]["name"] == ri.TEST_SET_NAME
    assert m["test_set"]["unchanged_since"] == ri.TEST_SET_SINCE
    assert m["test_set"]["n_chains"] == 2
    assert not any("retire" in key for key in m["test_set"])
    assert m["cuts"]["values"] == [0.15, 0.35, 0.70]
    assert m["code"]["build"]["commit"] == "c" * 40
    # the scoring and dataset-chain commits are recorded apart, each with what
    # it did: the scoring commit did not run the dataset chain
    scoring, chain = m["code"]["scoring"], m["code"]["dataset_chain"]
    assert scoring["pipeline_version"] == chain["pipeline_version"] == "trizod-cccccc"
    assert scoring["commit"] == "cccccc" and scoring["scope"] == ri.SCORING_SCOPE
    assert "dataset chain" not in scoring["scope"] and "splits" not in scoring["scope"]
    assert chain["scope"] == ri.CHAIN_SCOPE and "test set" in chain["scope"]
    assert "package_pipeline_version" not in m["code"]
    assert m["code"]["finalize"] is None or "commit" in m["code"]["finalize"]
    tp = m["threshold_protocol"]
    assert tp["framework_commit"]["commit"] == "f" * 40
    assert tp["results_json_sha256"] == ri.sha256_file(
        inputs["results"] / "results.json"
    )
    assert tp["rule"] == "disordered iff G >= t"
    snap = m["bmrb_snapshot"]
    assert snap["name"] == "bmrb_entries_2026-11-01"
    assert snap["n_entries"] == 3 and snap["n_files"] == 3
    assert snap["entry_list_sha256"] == "a" * 64
    assert (
        snap["files_table_sha256"]
        == m["files"]["provenance/bmrb_files.sha256"]["sha256"]
    )
    assert "xref_sources" in m
    assert m["uniprot_sequences"]["release"] == UNIPROT_MANIFEST["release"]
    assert m["uniprot_search"]["sequences_searched"] == 0
    assert m["leakage"]["rule"] == "either"
    assert m["parquet"]["split_counts"]["test_trizod"] == 2
    assert m["parquet"]["training_representatives"]["tolerant"] == 3
    assert not any("retire" in key for key in m["parquet"])
    assert set(m["parquet"]["split_counts"]) == {
        "train",
        "redundant",
        "test_trizod",
        "test_chezod117",
        "excluded",
    }


def test_sha256sums_checks_every_uploaded_file(release):
    out = release["out"]
    lines = (out / "SHA256SUMS").read_text().splitlines()
    listed = {}
    for line in lines:
        sha, rel = line.split("  ", 1)
        listed[rel] = sha
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == sha, rel
    assert set(listed) == _files(out) - {"SHA256SUMS"}


def test_bmrb_files_table_is_sha256sum_format_in_numeric_order(release, inputs):
    lines = (release["tree"] / "provenance" / "bmrb_files.sha256").read_text()
    lines = lines.splitlines()
    paths = [line.split("  ", 1)[1] for line in lines]
    assert paths == [
        "bmr1001/bmr1001_3.str",
        "bmr2001/bmr2001_3.str",
        "bmr3001/bmr3001_3.str",
    ]
    for line in lines:
        sha, rel = line.split("  ", 1)
        assert sha == ri.sha256_file(inputs["snapshot"] / rel)


def test_assembly_is_deterministic(inputs, release):
    """No file names its own output path any more, so two output folders hold
    byte-identical deposits."""
    out = inputs["root"] / "release_again"
    _assemble(inputs, out)
    first = release["out"]
    assert _files(out) == _files(first)
    for rel in sorted(_files(first)):
        assert (out / rel).read_bytes() == (first / rel).read_bytes(), rel
    # into the same path again: byte-identical everywhere
    again = _assemble(inputs, first, force=True)
    assert again == release["manifest"]


def test_rendered_docs_carry_this_builds_identity(release):
    out = release["out"]
    for name in ("README.md", "datasheet.md", "CHANGELOG.md"):
        text = (out / name).read_text()
        assert "{{" not in text and "<!-- Template" not in text, name
        assert ri.DATASET_VERSION in text, name
        assert "TriZOD test set (TriZOD2)" in text, name
        assert "TriZOD-test" not in text, name
        assert "CC BY 4.0" in text, name
        assert "UdonPred view" not in text and "999" not in text, name
        assert not re.search(
            r"leakage[- ]free|no train/test leakage", text, re.IGNORECASE
        ), name
    readme = (out / "README.md").read_text()
    flat = " ".join(readme.split())
    assert "split `test_trizod` (n = 2)" in flat
    assert (
        "scored by `cccccc`, split by `cccccc` (the dataset chain), built by `" in flat
    )
    assert "`known_issues.tsv`" in readme
    assert f"`{ri.PROVENANCE_ARCHIVE}`" in readme and ".zip" not in readme.replace(
        ri.PROVENANCE_ARCHIVE, ""
    )
    assert "scores.json" not in readme
    assert "Trizod348" in readme and "v0.3.0" in readme
    assert "test_retired" not in readme and "retired" not in readme
    datasheet = (out / "datasheet.md").read_text()
    assert "`provenance/class_balance.tsv`" in datasheet
    changelog = (out / "CHANGELOG.md").read_text()
    assert "not assessed" in changelog.lower()  # no --pkl-dir, --ionic-drivers
    flat = " ".join(changelog.split())
    assert "retrain models trained on v" + ri.PREVIOUS_VERSION in flat
    assert "float64" in flat and "Markley" not in flat
    assert "drops `16887_1_1_1`, `30185_1_1_1` and `50862_1_1_1`" in flat
    assert "**TriZOD test set (TriZOD2)** drops" in flat


def test_the_documents_are_short():
    """Each fact has one home: the README stays a page, the CHANGELOG lists
    changes only (best-practice research, 2026-11-28)."""
    from trizod import paths as repo_paths

    docs = repo_paths.repo_root() / "docs" / "dataset"
    limits = {"bundle-README.md": 2600, "datasheet.md": 2800, "CHANGELOG.md": 1700}
    for name, limit in limits.items():
        assert len((docs / name).read_text()) <= limit, name


def test_no_predictor_specific_view_ships(release):
    """The deposit holds TriZOD's own tables; the views one predictor trains on
    (UdonPred's JSONL, the SETH/ODiNPred-style FASTA) are made from the Parquet
    by `trizod dataset export-jsonl` / `trizod dataset deploy`, not shipped."""
    files = _files(release["out"])
    assert not [f for f in files if f.startswith("udonpred") or "disorder_trizod" in f]


def test_the_crosswalk_names_the_release_relatively(release):
    payload = json.loads(
        (release["tree"] / "provenance/crosswalk/test_set_crosswalk.json").read_text()
    )
    assert payload["release"]["path"] == "trizod_dataset.parquet"


def test_refuses_a_parquet_without_calibration(inputs, tmp_path, fast_residual):
    parquet = build_release_parquet(
        inputs["bundle"], tmp_path / "p.parquet", snapshot_dir=inputs["snapshot"]
    )
    with pytest.raises(SystemExit, match="calibration"):
        _assemble(inputs, tmp_path / "out", parquet=parquet, validation=None)
    manifest = _assemble(
        inputs,
        tmp_path / "out",
        parquet=parquet,
        validation=None,
        allow_uncalibrated=True,
    )
    assert manifest["threshold_protocol"] is None
    datasheet = (tmp_path / "out" / "datasheet.md").read_text()
    assert "not recorded" in datasheet  # the calibration set


def test_refuses_a_parquet_without_a_uniprot_mapping(inputs, tmp_path, fast_residual):
    parquet = build_release_parquet(
        inputs["bundle"],
        tmp_path / "p.parquet",
        snapshot_dir=inputs["snapshot"],
        results_dir=inputs["results"],
        overlaps=_overlaps(),
        uniprot=False,
    )
    with pytest.raises(SystemExit, match="--uniprot-source"):
        _assemble(inputs, tmp_path / "out", parquet=parquet)
    assert not (tmp_path / "out").exists()
    # a dry run: recorded as not used, never left out
    m = _assemble(inputs, tmp_path / "out", parquet=parquet, allow_unmapped=True)
    assert "uniprot_sequences" in m and m["uniprot_sequences"] is None
    assert "uniprot_search" in m and m["uniprot_search"] is None


def _stand_in_checkout(path: Path) -> Path:
    """A folder of links to what finalize reads from the code repository."""
    path.mkdir(parents=True)
    real = finalize.repo_paths.repo_root()
    for name in ("docs", "CITATION.cff", ".zenodo.json", "pyproject.toml"):
        (path / name).symlink_to(real / name)
    return path


def test_refuses_an_output_folder_holding_the_code_or_data(
    inputs, tmp_path, monkeypatch
):
    """--force replaces --out: never a folder that is or holds the code
    repository, the data root or the crosswalk's checkout."""
    code = _stand_in_checkout(tmp_path / "checkout")
    nested = _stand_in_checkout(tmp_path / "parent" / "checkout")
    data = tmp_path / "data_root"
    monkeypatch.setenv("TRIZOD_DATA_ROOT", str(data))
    for out, kw in (
        (code, {"root": code}),
        (nested.parent, {"root": nested}),
        (data, {}),
        (tmp_path / "x", {"crosswalk_root": tmp_path / "x" / "checkout"}),
    ):
        with pytest.raises(SystemExit, match="holds inputs"):
            _assemble(inputs, out, force=True, **kw)
    assert len(list(code.iterdir())) == len(list(nested.iterdir())) == 4


def test_refuses_a_bundle_whose_test_set_differs(inputs, tmp_path):
    bundle = tmp_path / "bundle"
    shutil.copytree(inputs["bundle"], bundle)
    (bundle / "test" / "TriZOD_test_set.fasta").write_text(">9999_1_1_1\nAAAA\n")
    with pytest.raises(SystemExit, match="not built from this bundle"):
        _assemble(inputs, tmp_path / "out", bundle=bundle)


def test_refuses_a_snapshot_with_another_entry_count(inputs, tmp_path):
    snap = write_snapshot(tmp_path / "bmrb", entry_ids=("1001",))
    with pytest.raises(SystemExit, match="entry files"):
        _assemble(inputs, tmp_path / "out", bmrb_dir=snap)
    # refused before the output folder was touched
    assert not (tmp_path / "out").exists()


def test_refuses_a_non_empty_output_without_force(inputs, release):
    with pytest.raises(SystemExit, match="not empty"):
        _assemble(inputs, release["out"])


#: A file name in backticks, as the rendered documents name files.
_FILE_NAME = re.compile(
    r"`([\w./<>-]+\.(?:md|tsv|json|parquet|zip|cff|sha256|fasta|txt|py))`"
)


def test_every_file_the_documents_name_ships(release):
    """A document of the deposit names only files of the deposit, of its
    archive, or of the code repository (by repository path). v0.4.2's
    LICENSE.md pointed to a CITATION.cff the deposit does not hold."""
    out, tree = release["out"], release["tree"]
    shipped = _files(tree) | _files(out)
    names = shipped | {Path(f).name for f in shipped}
    for doc in ("README.md", "datasheet.md", "CHANGELOG.md", "LICENSE.md"):
        for name in _FILE_NAME.findall((out / doc).read_text()):
            repo_path = name.split("/")[0] in ("trizod", "docs", "scripts")
            assert name in names or repo_path, (doc, name)
    assert "CITATION.cff" not in (out / "LICENSE.md").read_text()


def test_the_licence_cites_the_version_doi_when_it_is_known():
    assert "10.5281/zenodo.123" in finalize.license_text("10.5281/zenodo.123")
    text = finalize.license_text(None)
    assert "version DOI shown on this record's Zenodo page" in text
    assert ri.CONCEPT_DOI in text and "CITATION.cff" not in text


def test_refuses_a_scoring_commit_other_than_the_parquets(inputs, tmp_path):
    with pytest.raises(SystemExit, match="scoring_commit"):
        _assemble(inputs, tmp_path / "out", scoring_commit="trizod-dddddd")


def test_a_bundle_without_a_scoring_stamp_names_no_scoring_commit(tmp_path, inputs):
    """Bundles before v0.4.3 record only the dataset-chain commit; that commit
    is not assumed to have scored the entries."""
    bundle = tmp_path / "bundle"
    shutil.copytree(inputs["bundle"], bundle)
    manifest = json.loads((bundle / "MANIFEST.json").read_text())
    del manifest["scoring"]
    (bundle / "MANIFEST.json").write_text(json.dumps(manifest))
    assert ri.bundle_scoring_version(bundle) is None
    assert ri.bundle_pipeline_version(bundle) == "trizod-cccccc"
    # the Parquet names a scoring commit the bundle does not: refused
    with pytest.raises(SystemExit, match="scoring_commit"):
        _assemble(inputs, tmp_path / "out", bundle=bundle)


def test_a_parquet_that_records_no_scoring_commit_is_deposited_under_none(tmp_path):
    """'not recorded' in the Parquet means no commit: a deposit naming one is
    refused. A Parquet without the chain key (before v0.4.3) is not checked
    on it."""
    parquet = tmp_path / "t.parquet"
    meta = {"scoring_commit": "not recorded: the bundle has no scoring stamp"}
    chain = ri.chain_block("trizod-cccccc")
    with pytest.raises(SystemExit, match="scoring_commit"):
        finalize.check_commits(parquet, meta, ri.scoring_block("trizod-cccccc"), chain)
    finalize.check_commits(parquet, meta, ri.scoring_block(None), chain)


def test_commit_blocks_compare_by_full_sha_or_label():
    full = {"commit": "a" * 40, "dirty": False, "pipeline_version": "trizod-aaaaaaa"}
    assert ri.same_commit(full, {**full, "pipeline_version": "a" * 40})
    assert not ri.same_commit(full, {**full, "commit": "b" * 40})
    assert not ri.same_commit(full, {**full, "dirty": True})
    short = {"commit": "cccccc", "pipeline_version": "trizod-cccccc"}
    assert ri.same_commit(short, dict(short))
    assert not ri.same_commit(short, {"commit": None, "pipeline_version": None})


def test_refuses_identical_sequences_with_different_design_classes():
    rows = [
        {"id": "1_1_1_1", "sequence": "KKALL", "design_class": "de_novo"},
        {"id": "2_1_1_1", "sequence": "KKALL", "design_class": None},
    ]
    with pytest.raises(SystemExit, match="design_class"):
        finalize.check_design_classes(rows)
    finalize.check_design_classes(rows[:1])


def _excluded_table(path, *chains):
    path.write_text(
        "chain_id\treason\tevidence\tdate\n"
        + "".join(f"{c}\twrong_shifts\tfolded 13C\t2030-01-01\n" for c in chains)
    )
    return path


def test_an_excluded_chain_is_a_known_issue(inputs, tmp_path):
    rows = finalize.read_parquet(inputs["parquet"])[0]
    excluded = next(r["id"] for r in rows if r["split"] == "excluded")
    table = _excluded_table(tmp_path / "x.tsv", excluded, "99999_1_1_1")
    _, issues, summary = finalize.known_issues(
        rows, inputs["root"], reviewed=inputs["reviewed"], excluded=table
    )
    got = [i for i in issues if i[0] == excluded and i[1] == "excluded_wrong_shifts"]
    assert len(got) == 1 and "folded 13C; kept out of training" in got[0][2]
    assert summary["inputs"]["excluded_chains"] == "x.tsv"


def test_an_excluded_chain_outside_split_excluded_is_refused(inputs, tmp_path):
    rows = finalize.read_parquet(inputs["parquet"])[0]
    train = next(r["id"] for r in rows if r["split"] == "train")
    with pytest.raises(SystemExit, match="built without the table"):
        finalize.known_issues(
            rows,
            inputs["root"],
            reviewed=inputs["reviewed"],
            excluded=_excluded_table(tmp_path / "x.tsv", train),
        )


def test_a_chain_of_an_overridden_entry_is_a_known_issue(inputs, tmp_path):
    rows = [dict(r) for r in finalize.read_parquet(inputs["parquet"])[0]]
    target = next(r for r in rows if r["split"] == "excluded")
    target["is_bound"] = True
    table = tmp_path / "b.tsv"
    table.write_text(
        f"entry_id\tis_bound\treason\n{target['entry_id']}\ttrue\tthe sample lists ATP\n"
    )
    _, issues, summary = finalize.known_issues(
        rows, inputs["root"], reviewed=inputs["reviewed"], bound_overrides=table
    )
    got = [i for i in issues if i[1] == "is_bound_set_by_review"]
    assert [i[0] for i in got] == [target["id"]]
    assert got[0][2].startswith("the sample lists ATP; is_bound set true by review")
    assert summary["inputs"]["bound_overrides"] == "b.tsv"


# --------------------------------------------------------------------------- #
# the scored tiers' provenance stamp
# --------------------------------------------------------------------------- #


def test_a_stamp_admits_only_scores_of_this_code_and_snapshot(inputs, tmp_path):
    from trizod.dataset import scored

    sd = scored_dir(tmp_path / "scored")
    assert scored.problems(sd) and "no SCORED_BY.json" in scored.problems(sd)[0]
    scored.write_stamp(sd, inputs["snapshot"])
    stamp = scored.read_stamp(sd)
    assert stamp["bmrb_snapshot"]["name"] == inputs["snapshot"].name
    assert stamp["tiers"]["strict"]["records"] == 1
    assert stamp["scope"] == ri.SCORING_SCOPE
    assert scored.problems(sd, inputs["snapshot"]) == []
    other = tmp_path / "bmrb_entries_2030-01-01"
    shutil.copytree(inputs["snapshot"], other)
    assert any("snapshot" in p for p in scored.problems(sd, other))
    (sd / "strict" / "scores.json").write_text('{"ID": "2_1_1_1"}\n')
    assert any("changed after" in p for p in scored.problems(sd))


def test_a_stamp_of_other_scoring_code_is_refused(tmp_path, monkeypatch):
    from trizod.dataset import package_release, scored

    sd = scored_dir(tmp_path / "scored")
    scored.write_stamp(sd, tmp_path)
    monkeypatch.setattr(scored, "scoring_code_sha256", lambda: "0" * 64)
    assert any("scoring code differs" in p for p in scored.problems(sd))
    with pytest.raises(SystemExit, match="scoring code differs"):
        package_release.scoring_stamp(sd)
    with pytest.raises(SystemExit, match="cannot be used"):
        scored.main(["check", "--scored-dir", str(sd), "--bmrb-dir", str(tmp_path)])


def test_the_scoring_code_covers_what_decides_a_score_or_a_tier():
    from trizod.dataset import scored

    files = {
        p.relative_to(Path(scored.__file__).parents[1]).as_posix()
        for p in scored.scoring_code_files()
    }
    for need in ("trizod.py", "pipeline.py", "bmrb/bmrb.py", "lacs/lacs.py",
                 "scoring/scoring.py", "cli/main.py",
                 "dataset/data/withdrawn_entries.tsv",
                 "dataset/data/membrane_overrides.tsv"):  # fmt: skip
        assert need in files, need
    assert not any(f.startswith(("dataset/build", "figures/")) for f in files)
    # scoring never reads the exclusion table
    assert not {"dataset/excluded.py", "dataset/data/excluded_chains.tsv"} & files
    # nor the is_bound override table
    assert (
        not {"dataset/bound_overrides.py", "dataset/data/bound_overrides.tsv"} & files
    )


def test_render_template_refuses_unknown_placeholders():
    with pytest.raises(ValueError, match="no value"):
        finalize.render_template("v{{version}} {{nope}}", {"version": "1"})
    text = "<!-- Template: note -->\nv{{ version }}"
    assert finalize.render_template(text, {"version": "1"}) == "v1"


def test_calibration_input_with_the_same_data_is_accepted(
    inputs, tmp_path, fast_residual
):
    """The framework calibrates on the Parquet before its metadata is stamped:
    the same data under other metadata is the expected case."""
    unstamped = build_release_parquet(inputs["bundle"], tmp_path / "input.parquet")
    unstamped_overlaps = build_release_parquet(
        inputs["bundle"],
        tmp_path / "input2.parquet",
        overlaps=_overlaps(),
    )
    results = write_results(tmp_path / "fw", release=unstamped_overlaps)
    parquet = build_release_parquet(
        inputs["bundle"],
        tmp_path / "final.parquet",
        snapshot_dir=inputs["snapshot"],
        results_dir=results,
        overlaps=_overlaps(),
    )
    kw = {"parquet": parquet, "validation": None}
    # the Parquet records the input by file name only (no machine path) ...
    assert (
        finalize.meta_json(finalize.read_parquet(parquet)[1], "calibration")[
            "input_parquet"
        ]
        == "input2.parquet"
    )
    manifest = _assemble(inputs, tmp_path / "out0", **kw)
    assert manifest["threshold_protocol"]["input_data_identical_to_release"] is None
    # ... so the input is named with --calibration-input
    manifest = _assemble(
        inputs, tmp_path / "out", calibration_input=unstamped_overlaps, **kw
    )
    assert manifest["threshold_protocol"]["input_data_identical_to_release"] is True

    # other data (the overlap flags were not computed): refused
    results = write_results(tmp_path / "fw_other", release=unstamped)
    other = build_release_parquet(
        inputs["bundle"],
        tmp_path / "final_other.parquet",
        snapshot_dir=inputs["snapshot"],
        results_dir=results,
        overlaps=_overlaps(),
    )
    kw = {"parquet": other, "validation": None, "calibration_input": unstamped}
    with pytest.raises(SystemExit, match="data differ"):
        _assemble(inputs, tmp_path / "out2", **kw)
    manifest = _assemble(
        inputs, tmp_path / "out2", allow_calibration_mismatch=True, force=True, **kw
    )
    assert manifest["threshold_protocol"]["input_data_identical_to_release"] is False


def test_calibration_input_not_on_this_machine_is_recorded_unchecked(release):
    tp = release["manifest"]["threshold_protocol"]
    assert tp["input_data_identical_to_release"] is None
    assert tp["columns_added_after_calibration"] is None


def _without_columns(src, dst, drop):
    import pyarrow.parquet as pq

    table = pq.read_table(src)
    pq.write_table(table.drop_columns(list(drop)), dst)
    return dst


def test_calibration_input_without_the_sequence_group_is_the_same_data(
    inputs, tmp_path
):
    """The cuts were calibrated on a Parquet built before the same-sequence
    link existed. ``sequence_group`` and ``sequence_group_size`` are functions
    of ``sequence`` alone, which the framework does not read, so a release that
    adds them still carries the calibrated data -- on every column the input
    has. Any other added or changed column is still refused."""
    neutral = {
        "sequence_group",
        "sequence_group_size",
        "design_class",
        "test_component",
    }
    assert set(finalize.CALIBRATION_NEUTRAL_COLUMNS) == neutral
    full = build_release_parquet(
        inputs["bundle"],
        tmp_path / "full.parquet",
        overlaps=_overlaps(),
    )
    older = _without_columns(
        full, tmp_path / "older.parquet", finalize.CALIBRATION_NEUTRAL_COLUMNS
    )
    assert finalize.data_fingerprint(full) != finalize.data_fingerprint(older)
    shared = [
        c
        for c in finalize.parquet_columns(full)
        if c in finalize.parquet_columns(older)
    ]
    assert finalize.data_fingerprint(full, shared) == finalize.data_fingerprint(older)

    calibration = {"input_parquet": "older.parquet"}
    out = finalize.check_calibration_input(full, calibration, input_path=older)
    assert out["data_identical"] is True
    assert sorted(out["columns_added_after_calibration"]) == sorted(
        finalize.CALIBRATION_NEUTRAL_COLUMNS
    )
    same = finalize.check_calibration_input(full, calibration, input_path=full)
    assert same["data_identical"] is True
    assert same["columns_added_after_calibration"] == []

    # a column the framework could have read was added since: refused
    lacking = _without_columns(full, tmp_path / "lacking.parquet", ["pool_tier"])
    with pytest.raises(SystemExit, match="pool_tier"):
        finalize.check_calibration_input(full, calibration, input_path=lacking)
    out = finalize.check_calibration_input(
        full, calibration, allow_mismatch=True, input_path=lacking
    )
    assert out["data_identical"] is False


def test_calibration_input_without_design_class_is_the_same_data(inputs, tmp_path):
    """The v0.4.1 cuts were calibrated before ``design_class`` existed. It comes
    from a hand-curated entity list that the threshold framework does not read,
    so a release that adds it still carries the calibrated data."""
    full = build_release_parquet(
        inputs["bundle"],
        tmp_path / "full.parquet",
        overlaps=_overlaps(),
    )
    design = ["design_class"]
    older = _without_columns(full, tmp_path / "older.parquet", design)
    out = finalize.check_calibration_input(
        full, {"input_parquet": "older.parquet"}, input_path=older
    )
    assert out["data_identical"] is True
    assert out["columns_added_after_calibration"] == design


# --------------------------------------------------------------------------- #
# provenance: no machine paths; known issues of the released chains
# --------------------------------------------------------------------------- #


def test_no_shipped_file_names_a_path_of_this_machine(release, inputs):
    tree = release["tree"]
    root = str(inputs["root"].resolve())
    for p in tree.rglob("*"):
        if p.is_file() and p.suffix in (".json", ".md", ".tsv", ".cff", ""):
            assert root not in p.read_text(), p
    assert finalize.machine_paths(tree, [inputs["root"]]) == []
    cw = json.loads((tree / "provenance/crosswalk/test_set_crosswalk.json").read_text())
    source = {s["name"]: s["source"] for s in cw["sets"]}["v0.0.1_3"]
    assert source["spec"] == "fasta:earlier.fasta" and source["path"] == "earlier.fasta"


def test_machine_paths_finds_an_absolute_path(tmp_path):
    (tmp_path / "a.json").write_text('{"p": "/Users/someone/data/x.parquet"}')
    (tmp_path / "b.md").write_text(
        "relative data/raw/bmrb_entries and https://x.org/home/y"
    )
    hits = finalize.machine_paths(tmp_path, [])
    assert hits == ["a.json: /Users/"]


def test_scrub_json_paths_keeps_prose_and_relative_paths(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(
        json.dumps(
            {
                "path": str(tmp_path / "out" / "trizod_dataset.parquet"),
                "spec": f"fasta:{tmp_path / 'data' / 'external' / 't.fasta'}",
                "elsewhere": "/opt/other/thing.fasta",
                "url": "https://github.com/MarkusHaak/trizod",
                "embedded": f"calibrated on {tmp_path / 'data' / 'x.parquet'} today",
                "prose": "train/valid/test, see data/raw",
                "nested": [{"p": str(tmp_path / "bundle" / "scores")}],
            }
        )
    )
    assert finalize.scrub_json_paths(
        f, [tmp_path / "out", (tmp_path / "bundle", "<package bundle>/"), tmp_path]
    )
    got = json.loads(f.read_text())
    assert got == {
        "path": "trizod_dataset.parquet",
        "spec": "fasta:data/external/t.fasta",
        "elsewhere": "thing.fasta",
        "url": "https://github.com/MarkusHaak/trizod",
        "embedded": "calibrated on data/x.parquet today",
        "prose": "train/valid/test, see data/raw",
        "nested": [{"p": "<package bundle>/scores"}],
    }


def _known_issues(out):
    lines = (out / "known_issues.tsv").read_text().splitlines()
    assert lines[0] == "chain_id\tissue\tevidence"
    return [tuple(line.split("\t")) for line in lines[1:]]


#: Issue types that compared the release with an earlier, unpublished build or
#: test-set pin; the deposit describes the release as it is.
HISTORY_ISSUES = {
    "tier_move",
    "snapshot_drift",
    "sequence_alphabet_change",
    "pin_trimmed",
}
#: Strings that name development history, an internal audit or the dropped
#: predictor baseline; none may reach the rendered documents.
HISTORY_STRINGS = (
    "2026-11-11",
    "2026-11-17",
    "previous build",
    "pin of",
    "audit 2026",
    "release validation",
    "D18",
    "nearest_neighbour",
    "nearest-neighbour",
    "snapshot_drift",
    "pin_trimmed",
    "tier_move",
)


def test_known_issues_list_properties_of_the_released_chains(release):
    out = release["out"]
    rows = _known_issues(out)
    by = {(cid, issue): ev for cid, issue, ev in rows}
    # one row per chain whose deposited 273 K was read as not deposited
    assert by[("2003_1_1_1", "temperature_placeholder_rescore")] == (
        "deposited 273 K read as not deposited; scored at the 298 K default"
    )
    placeholder = {
        cid
        for cid, (_, extra) in CHAINS.items()
        if extra.get("temperature_placeholder")
    }
    assert {c for c, i, _ in rows if i == "temperature_placeholder_rescore"} == (
        placeholder
    )
    assert by[("2001_1_1_1", "reviewed_issue")] == "a reviewed note (split test_trizod)"
    assert not {i for _, i, _ in rows} & HISTORY_ISSUES
    # sorted, unique, and listed in MANIFEST
    assert rows == sorted(set(rows), key=lambda r: (ki_key(r[0]), r[1], r[2]))
    m = release["manifest"]
    assert m["known_issues"]["by_issue"]["temperature_placeholder_rescore"] == 1
    assert not set(m["known_issues"]["by_issue"]) & HISTORY_ISSUES
    assert set(m["known_issues"]["inputs"]) <= {"conditions", "construct_caveats",
                                                "ionic_drivers", "excluded_chains",
                                                "bound_overrides"}  # fmt: skip
    assert m["known_issues"]["inputs"]["excluded_chains"] == "excluded_chains.tsv"
    assert m["known_issues"]["inputs"]["bound_overrides"] == "bound_overrides.tsv"
    assert m["files"]["known_issues.tsv"]["n_rows"] == len(rows)


def ki_key(cid):
    from trizod.dataset.ids import natural_key

    return natural_key(cid)


def test_the_changelog_compares_with_the_previous_published_version_only(release):
    text = " ".join((release["out"] / "CHANGELOG.md").read_text().split())
    assert f"Changes since v{ri.PREVIOUS_VERSION} ({ri.PREVIOUS_VERSION_DATE})" in text
    assert "Tier moves" not in text and "development builds" not in text
    # the per-chain issues stay in known_issues.tsv: the CHANGELOG gives the count
    assert "`known_issues.tsv`, " in text and " rows." in text
    assert "`reviewed_issue`" not in text and "a reviewed note" not in text


def test_the_deposit_describes_the_release_without_development_history(release):
    """No comparison with an unpublished build, no internal audit name, no
    predictor baseline: in the rendered documents and known_issues.tsv."""
    out = release["out"]
    for name in ("README.md", "datasheet.md", "CHANGELOG.md", "known_issues.tsv"):
        text = (out / name).read_text()
        hits = [s for s in HISTORY_STRINGS if s in text]
        assert not hits, (name, hits)
    files = _files(release["tree"])
    assert "test/nearest_neighbour_baseline.json" not in files
    assert "test/TriZOD_test_set.provenance.json" not in files
    assert not any("snapshot_drift" in f for f in files)
    manifest = json.dumps(release["manifest"])
    for s in ("nearest_neighbour", "snapshot_drift", "previous_build", "pin_trimmed"):
        assert s not in manifest, s


def test_nothing_of_the_retirement_scheme_is_left():
    for name in ("RETIRED_REASONS", "retired_semantics", "describe_retired_reason"):
        assert not hasattr(ri, name), name
    assert not hasattr(finalize, "_retired_explained")
    assert ri.testset_label(400) == "TriZOD test set (TriZOD400)"


# --------------------------------------------------------------------------- #
# residual similarity, VALIDATION.md, inputs
# --------------------------------------------------------------------------- #


def test_the_validation_decisions_ship_beside_the_results(release):
    tree, manifest = release["tree"], release["manifest"]
    text = (tree / "provenance" / "VALIDATION.md").read_text()
    assert "{{" not in text and "<!-- Template" not in text
    for check in ("A3", "E21", "E20 / E22", "E26", "C8", "C12", "G37"):
        assert f"## {check}" in text, check
    assert "Pending" in text and "the TriZOD test set (TriZOD2)" in text
    assert manifest["validation"]["decisions"] == "provenance/VALIDATION.md"
    assert "provenance/VALIDATION.md" in manifest["files"]


def test_the_test_components_are_the_stated_resampling_unit(release):
    import pyarrow.parquet as pq

    out, manifest = release["out"], release["manifest"]
    t = pq.read_table(
        out / "trizod_dataset.parquet", columns=["split", "test_component"]
    )
    rows = list(zip(t["split"].to_pylist(), t["test_component"].to_pylist()))
    test = [c for split, c in rows if split == "test_trizod"]
    assert len(test) == manifest["parquet"]["split_counts"]["test_trizod"]
    assert all(c is not None for c in test)
    assert all(c is None for split, c in rows if split != "test_trizod")
    block = manifest["residual_similarity"]["test_components"]
    assert block["column"] == "test_component"
    assert block["components"] == len(set(test))
    assert "bootstrap_unit" in manifest["test_set"]
    readme = " ".join((out / "README.md").read_text().split())
    assert "resample `test_component`, not chains" in readme
    assert "resample chains or clusters" not in readme


def test_the_leakage_claim_is_the_searched_rule(release):
    readme = " ".join((release["out"] / "README.md").read_text().split())
    assert "no training chain aligns to a test chain" not in readme
    assert "as searched by mmseqs2" in readme
    assert "CheZOD-disjoint at cluster level" not in readme
    datasheet = " ".join((release["out"] / "datasheet.md").read_text().split())
    assert "--min-seq-id 0" in datasheet  # the full rule
    assert "lipopolysaccharide (LPS) micelles and bilayers" in datasheet


def test_residual_similarity_is_documented_and_counted(release):
    out, manifest = release["out"], release["manifest"]
    block = manifest["residual_similarity"]
    assert set(block) == {
        "test_components",
        "shared_accessions",
        "remote_homologs",
        "closest_training_chain",
        "shared_constructs",
    }
    assert block["shared_accessions"]["pairs_meeting_rule"] == 0
    header = (
        release["tree"] / "provenance" / "test_training_shared_accessions.tsv"
    ).read_text()
    assert header.splitlines()[0].split("\t")[-1] == "decision"
    datasheet = " ".join((out / "datasheet.md").read_text().split())
    n_remote = block["remote_homologs"]["test_chains"]
    assert f"{n_remote} test chains have a remote homologue in training" in datasheet
    assert block["shared_constructs"]["failing"] == []


def test_the_residual_similarity_table_describes_the_split(release):
    out, manifest = release["out"], release["manifest"]
    lines = (
        release["tree"] / "provenance" / "test_residual_similarity.tsv"
    ).read_text()
    lines = lines.splitlines()
    header = lines[0].split("\t")
    assert header[:3] == ["test_id", "length", "scored_residues"]
    assert {"best_pident", "best_bits", "meets_evalue_1e-3", "meets_27_bits"} <= set(
        header
    )
    assert not [c for c in header if "transferred" in c]  # no label transfer
    n_test = manifest["parquet"]["split_counts"]["test_trizod"]
    assert len(lines) - 1 == n_test
    block = manifest["residual_similarity"]["closest_training_chain"]
    assert block["table"] == "provenance/test_residual_similarity.tsv"
    assert block["test_chains"] == n_test
    assert (
        block["training_representatives"]
        == manifest["parquet"]["training_representatives"]["tolerant"]
    )
    meets = {
        "E ≤ 0.001": sum(ln.split("\t")[9] == "true" for ln in lines[1:]),
        "≥ 27 bits": sum(ln.split("\t")[10] == "true" for ln in lines[1:]),
    }
    assert block["closest_hit_meets"] == meets
    assert not [k for k in block if "baseline" in k or "auc" in k]
    datasheet = " ".join((out / "datasheet.md").read_text().split())
    assert "`provenance/test_residual_similarity.tsv`" in datasheet
    for name in ("README.md", "datasheet.md", "CHANGELOG.md"):
        assert "baseline" not in (out / name).read_text(), name


def test_croissant_lists_every_uploaded_file_with_its_checksum(release):
    out, manifest = release["out"], release["manifest"]
    sums = dict(
        reversed(line.split("  ", 1))
        for line in (out / "SHA256SUMS").read_text().splitlines()
    )
    doc = json.loads((out / "croissant.json").read_text())
    assert doc["conformsTo"] == [
        "http://mlcommons.org/croissant/1.0",
        "http://mlcommons.org/croissant/RAI/1.0",
    ]
    assert doc["version"] == ri.DATASET_VERSION
    assert doc["license"] == ri.DATA_LICENSE_URL
    dist = {d["contentUrl"]: d for d in doc["distribution"]}
    assert set(dist) == EXPECTED_FILES - {"croissant.json", "SHA256SUMS"}
    for rel, d in dist.items():
        assert d["@type"] == "cr:FileObject"
        assert d["sha256"] == sums[rel], rel
        assert d["contentSize"] == f"{(out / rel).stat().st_size} B", rel
    assert dist["trizod_dataset.parquet"]["encodingFormat"] == "application/x-parquet"
    assert dist[ri.PROVENANCE_ARCHIVE]["encodingFormat"] == "application/zip"
    assert manifest["croissant"]["distribution_excludes"] == [
        "croissant.json",
        "SHA256SUMS",
    ]


def test_no_deposit_text_dates_the_test_set(release):
    """The test set is named, never dated: "unchanged since v0.4.0" on a 0.4.1
    page reads as a stale version. The machine field ``unchanged_since`` stays."""
    import pyarrow.parquet as pq

    out = release["out"]
    for name in (
        "README.md",
        "datasheet.md",
        "CHANGELOG.md",
        "columns.md",
        "croissant.json",
    ):
        assert "unchanged since" not in (out / name).read_text(), name
    meta = pq.read_schema(out / "trizod_dataset.parquet").metadata
    assert all(b"unchanged since" not in v for v in meta.values())


def test_croissant_describes_every_parquet_column_and_the_splits(release):
    import pyarrow.parquet as pq

    out = release["out"]
    doc = json.loads((out / "croissant.json").read_text())
    sets = {rs["@id"]: rs for rs in doc["recordSet"]}
    assert set(sets) == {"splits", "chains"}
    names = pq.read_schema(out / "trizod_dataset.parquet").names
    fields = sets["chains"]["field"]
    assert [f["name"] for f in fields] == names
    by = {f["name"]: f for f in fields}
    assert by["gscores"]["dataType"] == "sc:Float" and by["gscores"]["repeated"]
    assert by["mask"]["dataType"] == "sc:Boolean" and by["mask"]["repeated"]
    assert by["length"]["dataType"] == "sc:Integer"
    assert "repeated" not in by["sequence"]
    assert by["split"]["references"] == {"field": {"@id": "splits/name"}}
    assert [s["name"] for s in by["xrefs"]["subField"]][:2] == ["db", "accession"]
    assert "G-score" in by["gscores"]["description"]
    for f in fields:
        src = f.get("source") or f["subField"][0]["source"]
        assert src["fileObject"] == {"@id": "trizod_dataset.parquet"}
        assert src["extract"] == {"column": f["name"]}
    split_values = {r["splits/name"]: r["splits/url"] for r in sets["splits"]["data"]}
    assert split_values["train"] == "cr:TrainingSplit"
    assert split_values["test_trizod"] == "cr:TestSplit"
    assert set(split_values) == {
        "train",
        "redundant",
        "test_trizod",
        "test_chezod117",
        "excluded",
    }
    for key in (
        "rai:dataCollection",
        "rai:dataPreprocessingProtocol",
        "rai:dataLimitations",
        "rai:dataUseCases",
        "rai:dataReleaseMaintenancePlan",
    ):
        assert doc[key], key
    assert any("BMRB" in s for s in [doc["rai:dataCollection"]])
    assert any(s.startswith("Score") for s in doc["rai:dataPreprocessingProtocol"])
    assert any(s.startswith("Intended.") for s in doc["rai:dataUseCases"])
    assert "is a fixed list" in doc["rai:dataReleaseMaintenancePlan"]


def test_croissant_loads_with_mlcroissant(release):
    mlc = pytest.importorskip("mlcroissant")
    ds = mlc.Dataset(str(release["out"] / "croissant.json"))

    def text(v):
        return v.decode() if isinstance(v, bytes) else v

    recs = list(ds.records("chains"))
    assert len(recs) == len(CHAINS)
    assert {text(r["chains/id"]) for r in recs} == set(CHAINS)
    assert all(len(r["chains/gscores"]) == r["chains/length"] for r in recs)
    splits = {text(r["splits/name"]) for r in ds.records("splits")}
    assert "test_trizod" in splits


def test_known_issue_inputs_ship_under_their_role(tmp_path):
    src = tmp_path / "caveat_log.tsv"
    src.write_text("class\tid\ndeut_uniform_2H\t1_1_1_1\n")
    out = tmp_path / "out"
    got = finalize.ship_known_issue_inputs(
        out, {"construct_caveats": src, "ionic_drivers": None}
    )
    assert got == {
        "construct_caveats": {
            "file": "provenance/known_issues_inputs/construct_caveats.tsv",
            "source": "caveat_log.tsv",
            "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        }
    }
    inputs = out / "provenance" / "known_issues_inputs"
    assert (inputs / "construct_caveats.tsv").read_text() == (src.read_text())
    assert set(finalize.KNOWN_ISSUE_INPUTS) == {"construct_caveats", "ionic_drivers"}


@pytest.mark.parametrize(
    "flag",
    ["--previous-build", "--previous-label", "--previous-bmrb-dir", "--snapshot-drift"],
)
def test_the_history_options_are_gone(flag):
    """The deposit compares with no earlier build: finalize takes none."""
    from typer.testing import CliRunner

    from trizod.cli.main import app

    base = ["dataset", "finalize", "--parquet", "p", "--shifts", "s", "--bundle",
            "b", "--bmrb-dir", "d", "--out", "o"]  # fmt: skip
    result = CliRunner().invoke(app, [*base, flag, "x"])
    assert result.exit_code != 0
    with pytest.raises(SystemExit):
        finalize.main([*base[2:], flag, "x"])


def _offset_tables(tmp_path, applied):
    import pyarrow as pa
    import pyarrow.parquet as pq

    main = tmp_path / "main.parquet"
    pq.write_table(
        pa.table({"id": ["1_1_1_1", "2_1_1_1"], "total_off_CA_ppm": [0.5, None]}), main
    )
    shifts = tmp_path / "shifts.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["1_1_1_1", "1_1_1_1", "2_1_1_1"],
                "atom_id": ["CA", "N", "CA"],
                "offset_applied_ppm": [applied, 9.0, None],
                "is_backbone": [True, True, True],
            }
        ),
        shifts,
    )
    return shifts, main


def test_a_shift_table_with_other_offsets_is_refused(tmp_path):
    finalize.check_shift_offsets(*_offset_tables(tmp_path, 0.5))
    with pytest.raises(SystemExit, match="another build"):
        finalize.check_shift_offsets(*_offset_tables(tmp_path, 0.25))


def _null_slot_tables(tmp_path, total, applied=None):
    """Chain 3: every CA value failed the scorer's read (Val_err > 1.3 ppm), so
    its CA rows carry no applied offset; the scorer still states ``total``."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    main = tmp_path / "main_null.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["1_1_1_1", "3_1_1_1"],
                "total_off_CA_ppm": pa.array([0.5, total], pa.float64()),
            }
        ),
        main,
    )
    shifts = tmp_path / "shifts_null.parquet"
    pq.write_table(
        pa.table(
            {
                "id": ["1_1_1_1", "3_1_1_1", "3_1_1_1"],
                "atom_id": ["CA", "CA", "CA"],
                "offset_applied_ppm": pa.array([0.5, applied, applied], pa.float64()),
                "is_backbone": [True, True, True],
            }
        ),
        shifts,
    )
    return shifts, main


def test_a_slot_the_scorer_read_no_value_of_passes_at_zero_or_null(tmp_path):
    # the scorer writes 0.0 for a slot it read no value of (LACS default,
    # fewer than 4 values); the shift table leaves it null
    finalize.check_shift_offsets(*_null_slot_tables(tmp_path, 0.0))
    finalize.check_shift_offsets(*_null_slot_tables(tmp_path, None))
    with pytest.raises(SystemExit, match="3_1_1_1"):
        finalize.check_shift_offsets(*_null_slot_tables(tmp_path, 0.3))
    # a stated offset is still compared
    with pytest.raises(SystemExit, match="3_1_1_1"):
        finalize.check_shift_offsets(*_null_slot_tables(tmp_path, 0.0, applied=0.2))


def test_a_shift_table_without_a_chain_of_the_parquet_is_refused(inputs, release):
    meta = finalize.read_parquet(inputs["parquet"])[1]
    ids = {r["id"] for r in finalize.read_parquet(inputs["parquet"])[0]}
    finalize.check_shifts(inputs["shifts"], meta, ids)
    with pytest.raises(SystemExit, match="lacks 1 chains"):
        finalize.check_shifts(inputs["shifts"], meta, ids | {"9_9_9_9"})
