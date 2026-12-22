"""Version, licence and test-set name agree across the release documents, and
the documents carry no stale counts or overclaims (release audit 2026-11-17,
G36 and D16).

The README, datasheet and CHANGELOG are templates rendered by ``trizod dataset
finalize`` with the build's own counts (``tests/test_finalize.py`` renders
them); here the committed sources are checked."""

import json
import re
import tomllib

import pytest

from trizod import paths
from trizod.cli.main import app
from trizod.dataset import finalize
from trizod.dataset import release_info as ri
from trizod.dataset.paths import PINNED_TESTSET
from trizod.io.fasta import count_fasta

ROOT = paths.ROOT
DOCS = ROOT / "docs" / "dataset"
TEMPLATES = [DOCS / name for name in finalize.TEMPLATES]

#: Every file that states the release identity or describes the split.
WORDING_SCOPE = [
    *TEMPLATES,
    DOCS / "dataset-construction.md",
    DOCS / "columns.md",
    ROOT / "CITATION.cff",
    ROOT / ".zenodo.json",
    ROOT / "CLAUDE.md",
    ROOT / "README.md",
    ROOT / "scripts" / "build_parquet_dataset.py",
    *sorted((ROOT / "trizod").rglob("*.py")),
]
OVERCLAIM = re.compile(
    r"leakage[- ]free|leak-free|no train/test leakage|with no (train/test )?leakage"
    r"|free of (test-set )?leakage",
    re.IGNORECASE,
)


def test_pyproject_states_the_dataset_version():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert data["project"]["version"] == ri.DATASET_VERSION


def test_citation_cff_is_the_dataset_with_its_licence_and_test_set():
    text = (ROOT / "CITATION.cff").read_text()
    assert "type: dataset" in text
    assert f'version: "{ri.DATASET_VERSION}"' in text
    assert f"license: {ri.DATA_LICENSE}" in text
    assert "MIT" in text  # the code licence is stated beside it
    assert ri.TEST_SET_NAME in text


def test_zenodo_json_states_version_licence_and_test_set():
    data = json.loads((ROOT / ".zenodo.json").read_text())
    assert data["version"] == ri.DATASET_VERSION
    assert data["license"] == "cc-by-4.0"
    assert ri.TEST_SET_NAME in data["description"]
    assert "unchanged since" not in data["description"]
    assert "MIT" in data["notes"] and "BMRB" in data["notes"]
    assert data["upload_type"] == "dataset"


def test_finalize_accepts_the_repository_metadata():
    finalize.check_repo_metadata(ri.DATASET_VERSION, ROOT)


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.name)
def test_templates_take_version_licence_and_test_set_from_the_build(path):
    text = path.read_text()
    for placeholder in ("version", "test_set_name", "data_license"):
        assert "{{" + placeholder + "}}" in text, placeholder
    if path.name != "CHANGELOG.md":
        assert "{{test_set_label}}" in text or "{{n_test}}" in text


@pytest.mark.parametrize("path", TEMPLATES, ids=lambda p: p.name)
def test_templates_type_no_counts(path):
    """Counts come from the build. A thousands-separated number typed into a
    template is a count that will go stale."""
    text = finalize._TEMPLATE_NOTE.sub("", path.read_text())
    assert not re.findall(r"\b\d{1,3},\d{3}\b", text)


def test_a_change_to_the_test_set_list_is_stated_in_the_changelog():
    """A version that changes the list (TEST_SET_SINCE == DATASET_VERSION)
    names every chain its pin dropped in the CHANGELOG template; the pin's
    provenance records the same version."""
    prov = json.loads(PINNED_TESTSET.with_suffix(".provenance.json").read_text())
    assert prov["test_set_since"] == ri.TEST_SET_SINCE
    if ri.TEST_SET_SINCE != ri.DATASET_VERSION:
        pytest.skip("the test set list is unchanged in this version")
    changelog = (DOCS / "CHANGELOG.md").read_text()
    for chain in prov["dropped"]:
        assert f"`{chain}`" in changelog, chain


def test_record_metadata_names_the_test_set_by_its_pinned_size():
    """``.zenodo.json``, ``CITATION.cff`` and the README type the test set's
    label, and other documents its short name (``TriZOD397``); both must count
    the chains of the pin."""
    n = count_fasta(PINNED_TESTSET)
    label = ri.testset_label(n)
    assert label in json.loads((ROOT / ".zenodo.json").read_text())["description"]
    for name in ("CITATION.cff", "README.md"):
        assert label in " ".join((ROOT / name).read_text().split()), name
    for path in WORDING_SCOPE:
        for hit in set(re.findall(r"TriZOD\d+", path.read_text())):
            assert hit == ri.testset_short_name(n), f"{path.name}: {hit}"


def test_construction_note_states_version_licence_and_test_set():
    text = (DOCS / "dataset-construction.md").read_text()
    assert f"v{ri.DATASET_VERSION}" in text
    assert ri.TEST_SET_NAME in text
    assert "CC BY 4.0" in text and "MIT" in text


@pytest.mark.parametrize(
    "path", WORDING_SCOPE, ids=lambda p: p.relative_to(ROOT).as_posix()
)
def test_no_leakage_overclaim(path):
    hits = OVERCLAIM.findall(path.read_text())
    assert not hits, f"{path}: {hits}"


def test_cli_help_states_what_is_controlled():
    from typer.testing import CliRunner

    out = CliRunner().invoke(app, ["dataset", "--help"]).output
    assert not OVERCLAIM.search(out)
    assert "30 % identity" in out


def test_no_stale_mask_rule_or_membrane_claims():
    for path in [*TEMPLATES, DOCS / "dataset-construction.md", DOCS / "columns.md"]:
        text = path.read_text()
        assert "k == 0" not in text, path
        assert not re.search(r"annotation only|never filtered", text), path


def test_package_and_cli_default_to_the_dataset_version():
    from trizod.dataset import package_release

    assert package_release.DEFAULT_VERSION == ri.DATASET_VERSION
    src = (ROOT / "trizod" / "cli" / "main.py").read_text()
    assert '"2026-07"' not in src


def test_citation_cff_matches_zenodo_and_lists_every_version_doi():
    """Re-audit 2026-11-17b, G36: CITATION.cff describes the dataset, points to
    the deposit's LICENSE.md, lists the version DOIs and agrees with
    .zenodo.json on the title and the affiliations."""
    text = (ROOT / "CITATION.cff").read_text()
    zen = json.loads((ROOT / ".zenodo.json").read_text())
    assert f'title: "{zen["title"]}"' in text
    assert "LICENSE.md" in text and "see LICENSE)" not in text
    assert "the code in this repository" not in text
    for creator in zen["creators"]:
        assert f'affiliation: "{creator["affiliation"]}"' in text, creator["name"]
    cff_order = re.findall(r"(?m)^  - family-names: (.+)$", text)
    assert cff_order == [c["name"].split(",")[0] for c in zen["creators"]]
    assert finalize.version_doi(text, "0.2.0") == "10.5281/zenodo.21309964"
    assert finalize.version_doi(text, "0.3.0") == "10.5281/zenodo.21381698"
    assert finalize.version_doi(text, "0.4.0") == "10.5281/zenodo.24346183"
    assert finalize.version_doi(text, "0.4.1") == "10.5281/zenodo.24478790"
    assert finalize.version_doi(text, "0.4.2") == "10.5281/zenodo.24722871"
    doi = finalize.version_doi(text, ri.DATASET_VERSION)
    assert doi is None or doi.startswith("10.5281/zenodo.")


def test_an_unpublished_version_has_no_doi_and_no_release_date_yet():
    """Until the Zenodo draft reserves it, the version DOI is the placeholder,
    and the release date is set only on publication: a stale date-released
    would date the new version with the previous one's day (croissant.json
    reads it)."""
    from trizod.dataset import croissant

    text = (ROOT / "CITATION.cff").read_text()
    if finalize.version_doi(text, ri.DATASET_VERSION) is None:
        assert f"{finalize.DOI_PLACEHOLDER}" in text
        assert croissant.date_released(text) is None


def test_readme_states_the_current_version_and_the_test_gate():
    text = (ROOT / "README.md").read_text()
    assert f"v{ri.DATASET_VERSION}" in text
    assert "is v0.3.0" not in text and "latest version v0.3.0" not in text
    assert "uv run --with pyarrow python -m pytest tests/" in text


def test_docs_type_no_tier_counts_of_a_build():
    """docs/filtering.md states no tier sizes (they live in each release's
    CHANGELOG), and nothing says the build-internal scores.json holds nulls."""
    filtering = (ROOT / "docs" / "filtering.md").read_text()
    assert "11,305 → 10,811" not in filtering and "4,245 → 3,957" not in filtering
    for path in [*TEMPLATES, DOCS / "columns.md"]:
        assert "null in scores.json" not in path.read_text(), path
        assert "null in `scores.json`" not in path.read_text(), path


def test_the_column_dictionary_introduces_the_sequence_group():
    """How to overlay replicate measurements of one sequence lives in the column
    dictionary and the Parquet metadata, not in the one-screen README."""
    text = (DOCS / "columns.md").read_text()
    assert "`sequence_group`" in text and "sequence_group_semantics" in text


#: Development history, internal audit names and the dropped predictor
#: baseline: the deposit describes the release as it is and compares it with
#: the previous published version only.
HISTORY = re.compile(
    r"2026-11-1[0-9]|previous build|build of record|pin of|audit 2026|"
    r"release validation|\bD18\b|\bE2[0-9]\b|round [0-9]|nearest[_-]neighbour|"
    r"snapshot[_ ]drift|pin_trimmed|tier_move|previous_build|rescore_summary|"
    r"alphabet_changes"
)


@pytest.mark.parametrize(
    "path",
    [
        *TEMPLATES,
        DOCS / "known_issues_reviewed.tsv",
        ROOT / "trizod" / "dataset" / "data" / "shared_construct_review.tsv",
    ],
    ids=lambda p: p.name,
)
def test_shipped_sources_carry_no_development_history(path):
    """What finalize renders or copies into the deposit names no earlier
    unpublished build, no test-set pin history and no internal audit."""
    text = finalize._TEMPLATE_NOTE.sub("", path.read_text())
    hits = sorted({m.group(0) for m in HISTORY.finditer(text)})
    assert not hits, f"{path.name}: {hits}"
