"""The reviewed ``is_bound`` overrides (``trizod/dataset/data/bound_overrides.tsv``).

``is_bound`` is built from an entry's entity records
(:func:`trizod.dataset.composition.detect_bound`). An entry that names its
partner only elsewhere -- a sample component, the assembly's ligand count or a
row without an entity, the entry title -- reads as unbound. The table lists
such entries after review; ``trizod dataset build`` sets their ``is_bound``
before anything reads it, so their chains enter no training pool and the
Parquet's ``is_bound`` says so. ``trizod dataset finalize`` lists every
released chain of a listed entry in ``known_issues.tsv``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from tests._mmseqs_helpers import write_chezod117
from tests._stubs import TIERS, scored_record
from tests._stubs import run_build as _run_build
from trizod.dataset import bound_overrides as bo
from trizod.dataset import build
from trizod.dataset import known_issues as ki
from trizod.io.fasta import read_fasta

SEQ_A = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"  # 33 aa
SEQ_B = "GSHMSEQDLRALLEEAAKRGNPEEVRKLLEKG"  # 32 aa
SEQ_C = "MDEKLNQAIQEALRKGDKEGALKLLEEALK"  # 30 aa

HEADER = "entry_id\tis_bound\treason\n"


def _table(path: Path, *rows: tuple[str, str, str]) -> Path:
    path.write_text(HEADER + "".join("\t".join(r) + "\n" for r in rows))
    return path


def _strict(*records):
    """Records whose strictest tier is strict: written to every tier."""
    return {tier: list(records) for tier in TIERS}


def _pool_ids(final: Path) -> set[str]:
    ids: set[str] = set()
    for tier in TIERS:
        ids |= set(read_fasta(final / tier / f"{tier}.fasta"))
        with (final / tier / f"{tier}_all_ranked.tsv").open() as fh:
            next(fh)
            ids |= {line.split("\t", 1)[0] for line in fh if line.strip()}
    return ids


# --------------------------------------------------------------------------- #
# reading the table
# --------------------------------------------------------------------------- #


def test_a_table_reads_as_entry_id_to_override(tmp_path):
    path = _table(
        tmp_path / "b.tsv",
        ("2261", "true", "the sample lists 6-AHA with no entity behind it"),
        ("39", "false", "only an acetyl cap is a non-polymer entity"),
    )
    table = bo.load_bound_overrides(path)
    assert table == {
        "2261": bo.BoundOverride(
            "2261", "true", "the sample lists 6-AHA with no entity behind it"
        ),
        "39": bo.BoundOverride(
            "39", "false", "only an acetyl cap is a non-polymer entity"
        ),
    }
    assert table["2261"].bound is True
    assert table["39"].bound is False


@pytest.mark.parametrize(
    ("row", "match"),
    [
        (("2261_1_1_1", "true", "a chain ID"), "no BMRB entry ID"),
        (("2261", "yes", "not true or false"), "yes"),
        (("2261", "true", ""), "no reason"),
    ],
)
def test_a_malformed_row_is_refused(tmp_path, row, match):
    with pytest.raises(ValueError, match=match):
        bo.load_bound_overrides(_table(tmp_path / "b.tsv", row))


def test_a_duplicated_entry_is_refused(tmp_path):
    path = _table(tmp_path / "b.tsv", ("1", "true", "a"), ("1", "true", "b"))
    with pytest.raises(ValueError, match="duplicate"):
        bo.load_bound_overrides(path)


# --------------------------------------------------------------------------- #
# the committed table
# --------------------------------------------------------------------------- #

#: Reviewed (known issue ``is_bound_partner_not_listed`` of v0.4.3) and left
#: out: nothing in the entry's own records names the partner. The cytochrome c
#: entries deposit no heme, the metallothioneins no metal and no statement of
#: it; 5398 is zinc-bound only by its shifts, which repeat those of entry 5668.
NOT_OVERRIDDEN = {"97", "243", "248", "274", "5398"}


def test_the_committed_table_sets_the_reviewed_partners_bound():
    table = bo.load_bound_overrides()
    assert bo.BOUND_OVERRIDES_TSV.parent == Path(bo.__file__).parent / "data"
    assert len(table) == 58
    assert {o.is_bound for o in table.values()} == {"true"}
    assert {"2261", "6060", "6820", "26615", "26661", "53093"} <= set(table)
    assert not NOT_OVERRIDDEN & set(table)


def test_no_committed_override_touches_a_pinned_test_chain():
    from trizod.dataset.paths import resolve_paths

    pinned = read_fasta(resolve_paths().pinned_testset)
    assert not {cid.split("_")[0] for cid in pinned} & set(bo.load_bound_overrides())


def test_an_overridden_entry_has_no_contradicting_reviewed_known_issue():
    """The reviewed table said "is_bound is false" of these chains; the override
    makes that wrong, so its row moves to the override's reason."""
    from trizod import paths

    overridden = set(bo.load_bound_overrides())
    lines = (paths.ROOT / ki.REVIEWED_TSV).read_text().splitlines()[1:]
    stale = [
        line.split("\t")[0]
        for line in lines
        if line.split("\t")[1] == "is_bound_partner_not_listed"
        and line.split("_")[0] in overridden
    ]
    assert stale == []


# --------------------------------------------------------------------------- #
# applying it to the composition table
# --------------------------------------------------------------------------- #


def test_apply_sets_is_bound_and_reports_what_it_did():
    comp = {
        "1": {"is_bound": False},
        "2": {"is_bound": True},
        "3": {"is_bound": True},
    }
    table = {
        "1": bo.BoundOverride("1", "true", "a"),
        "2": bo.BoundOverride("2", "true", "b"),
        "3": bo.BoundOverride("3", "false", "c"),
        "4": bo.BoundOverride("4", "true", "d"),
    }
    report = bo.apply_bound_overrides(comp, table)
    assert comp == {
        "1": {"is_bound": True},
        "2": {"is_bound": True},
        "3": {"is_bound": False},
    }
    assert report == {"changed": ["1", "3"], "unchanged": ["2"], "not_parsed": ["4"]}


# --------------------------------------------------------------------------- #
# the build
# --------------------------------------------------------------------------- #


def test_an_overridden_entry_enters_no_pool(tmp_path, capsys):
    """Every chain of the entry leaves every pool; an identical sequence of
    another entry takes over as representative; the composition table, which
    the Parquet's is_bound reads, says bound; the summary names the table."""
    table = _table(
        tmp_path / "b.tsv",
        ("2261", "true", "the sample lists 6-AHA"),
        ("9999", "true", "not in this snapshot"),
    )
    final = _run_build(
        tmp_path,
        _strict(
            scored_record("2261_1_1_1", SEQ_A, 33),
            scored_record("2261_2_1_1", SEQ_B, 33),
            scored_record("777_1_1_1", SEQ_A, 20),
            scored_record("100_1_1_1", SEQ_C, 30),
        ),
        "--bound-overrides",
        str(table),
    )
    assert not {"2261_1_1_1", "2261_2_1_1"} & _pool_ids(final)
    for tier in TIERS:
        assert read_fasta(final / tier / f"{tier}.fasta") == {
            "777_1_1_1": SEQ_A,
            "100_1_1_1": SEQ_C,
        }
    comp = pd.read_csv(final / "_composition_cache.csv", dtype={"entryID": str})
    assert dict(zip(comp["entryID"], comp["is_bound"])) == {
        "2261": True,
        "777": False,
        "100": False,
    }
    summary = json.loads((final / "final_dataset_summary.json").read_text())
    assert summary["bound_overrides"]["file"] == "b.tsv"
    assert summary["bound_overrides"]["n_entries"] == 2
    assert summary["bound_overrides"]["changed"] == ["2261"]
    assert summary["bound_overrides"]["not_parsed"] == ["9999"]
    assert summary["tiers"]["strict"]["dropped_bound"] == 2
    assert "9999" in capsys.readouterr().out


def test_an_overridden_entry_leaves_the_declared_partner_review(tmp_path):
    """declared_partners.tsv lists unbound entries only; a reviewed one is bound."""
    comp = {"10": {"is_bound": False}, "11": {"is_bound": False}}
    partners = {
        "10": {"declared_organic_ligands": 1},
        "11": {"declared_organic_ligands": 1},
    }
    bo.apply_bound_overrides(comp, {"10": bo.BoundOverride("10", "true", "x")})
    assert build.declared_partner_review(comp, partners)["entryID"].tolist() == ["11"]


def test_the_committed_table_is_the_default(tmp_path):
    final = _run_build(
        tmp_path,
        _strict(
            scored_record("2261_1_1_1", SEQ_A, 30),
            scored_record("100_1_1_1", SEQ_C, 30),
        ),
    )
    assert build.resolve_bound_overrides(None) == bo.BOUND_OVERRIDES_TSV
    assert "2261_1_1_1" not in _pool_ids(final)
    assert "100_1_1_1" in _pool_ids(final)


@pytest.mark.parametrize("same", ["id", "sequence"])
def test_overriding_a_pinned_test_chain_stops_the_build(tmp_path, same):
    from trizod.dataset.paths import resolve_paths

    pin_id, pin_seq = next(iter(read_fasta(resolve_paths().pinned_testset).items()))
    chain = pin_id if same == "id" else "424242_1_1_1"
    table = _table(tmp_path / "b.tsv", (chain.split("_")[0], "true", "x"))
    with pytest.raises(SystemExit, match="pinned TriZOD test set"):
        _run_build(
            tmp_path,
            _strict(
                scored_record(chain, pin_seq, 30), scored_record("100_1_1_1", SEQ_C, 30)
            ),
            "--bound-overrides",
            str(table),
        )


def test_a_twin_of_a_pinned_sequence_outside_strict_may_be_overridden(tmp_path):
    """The pin is resolved by sequence against the strict pool, so a chain that
    is not scored at strict cannot move a test chain (51450_1_1_1, a tolerant
    copy of the test chain 51326_1_1_1)."""
    from trizod.dataset.paths import resolve_paths

    pin_id, pin_seq = next(iter(read_fasta(resolve_paths().pinned_testset).items()))
    twin = scored_record("424242_1_1_1", pin_seq, 33)
    by_tier = _strict(scored_record(pin_id, pin_seq, 30))
    by_tier["unfiltered"].append(twin)
    by_tier["tolerant"].append(twin)
    final = _run_build(
        tmp_path,
        by_tier,
        "--bound-overrides",
        str(_table(tmp_path / "b.tsv", ("424242", "true", "x"))),
    )
    assert "424242_1_1_1" not in _pool_ids(final)
    assert read_fasta(final / "strict" / "strict.fasta") == {pin_id: pin_seq}


def test_overriding_a_chezod117_chain_stops_the_build(tmp_path):
    write_chezod117(tmp_path / "root", {"15711_1_1_1": SEQ_A}, None)
    table = _table(tmp_path / "b.tsv", ("15711", "true", "x"))
    with pytest.raises(SystemExit, match="CheZOD117"):
        _run_build(
            tmp_path,
            _strict(
                scored_record("15711_1_1_1", SEQ_A, 30),
                scored_record("100_1_1_1", SEQ_C, 30),
            ),
            "--bound-overrides",
            str(table),
        )


# --------------------------------------------------------------------------- #
# the known issues of a release
# --------------------------------------------------------------------------- #


def test_each_released_chain_of_an_overridden_entry_is_a_known_issue(tmp_path):
    table = _table(
        tmp_path / "b.tsv",
        ("53093", "true", "the sample lists GA-pyridine"),
        ("9999", "true", "not released"),
    )
    rows_by_id = {
        "53093_1_1_1": {"entry_id": "53093", "split": "excluded", "is_bound": True},
        "53093_2_1_1": {"entry_id": "53093", "split": "excluded", "is_bound": True},
        "100_1_1_1": {"entry_id": "100", "split": "train", "is_bound": False},
    }
    rows = ki.bound_overrides(table, rows_by_id)
    assert [(cid, issue) for cid, issue, _ in rows] == [
        ("53093_1_1_1", "is_bound_set_by_review"),
        ("53093_2_1_1", "is_bound_set_by_review"),
    ]
    assert rows[0][2].startswith("the sample lists GA-pyridine; is_bound set true")
    assert rows[0][2].endswith("(split excluded)")


def test_a_release_built_without_the_table_is_refused(tmp_path):
    table = _table(tmp_path / "b.tsv", ("2261", "true", "x"))
    rows_by_id = {
        "2261_1_1_1": {"entry_id": "2261", "split": "train", "is_bound": False}
    }
    with pytest.raises(SystemExit, match="built without the table"):
        ki.bound_overrides(table, rows_by_id)
