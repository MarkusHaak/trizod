"""The curated designed-protein list (trizod/dataset/designed.py)."""

import pytest

from trizod.dataset import designed as dz

HEADER = "\t".join(dz.COLUMNS)


def _write(tmp_path, *rows, header=HEADER):
    path = tmp_path / "designed.tsv"
    path.write_text("\n".join(["# comment", header, *rows]) + "\n")
    return path


def test_loads_rows_keyed_by_entry_and_entity(tmp_path):
    path = _write(
        tmp_path,
        "30312\t1\tde_novo\ttext\tmini-protein",
        "4000\t2\tredesigned\tpdb_denovo\tcore repack",
    )
    got = dz.load_designed(path)
    assert set(got) == {("30312", "1"), ("4000", "2")}
    assert got[("4000", "2")].design_class == "redesigned"


@pytest.mark.parametrize(
    ("rows", "header", "match"),
    [
        (["1\t1\tnatural\tx\ty"], HEADER, "design_class"),
        (["1\t1\tde_novo\tx\ty", "1\t1\tde_novo\tx\ty"], HEADER, "duplicate"),
        (["1\t1\tde_novo\tx"], HEADER, "expected"),
        ([], "entry_id\tclass", "header"),
    ],
    ids=["unknown_class", "duplicate_entity", "missing_field", "wrong_header"],
)
def test_malformed_lists_raise(tmp_path, rows, header, match):
    with pytest.raises(ValueError, match=match):
        dz.load_designed(_write(tmp_path, *rows, header=header))


def test_committed_list_loads_and_is_entity_level():
    got = dz.load_designed()
    assert got, "the committed list is empty"
    assert all(k == (v.entry_id, v.entity_id) for k, v in got.items())
    assert {v.design_class for v in got.values()} <= set(dz.DESIGN_CLASSES)


def _rows(*items):
    return [{"id": i, "sequence": s, "design_class": c} for i, s, c in items]


def test_a_sequence_with_two_classes_is_reported():
    rows = _rows(
        ("16332_1_1_1", "KKALL", "de_novo"),
        ("16333_1_1_1", "KKALL", None),
        ("1_1_1_1", "MKV", None),
        ("2_1_1_1", "MKV", None),
    )
    assert dz.inconsistent_sequences(rows, exceptions={}) == {
        "KKALL": {"de_novo": ["16332_1_1_1"], None: ["16333_1_1_1"]}
    }
    assert dz.inconsistent_sequences(rows, exceptions={"16333_1_1_1": "why"}) == {}


def test_the_build_and_finalize_name_one_remedy_for_a_class_split():
    rows = _rows(("1_1_1_1", "KKALL", "de_novo"), ("2_1_1_1", "KKALL", None))
    problem = dz.design_class_problem(rows)
    assert problem.startswith("1 sequences carry different design_class values")
    assert "designed_entities.tsv" in problem
    assert "design_class_exceptions.tsv" in problem
    assert dz.design_class_problem(rows[:1]) is None


def test_the_committed_list_classes_the_redeposited_designed_peptides():
    """Five designed peptides deposited again were missed by the screen in
    v0.4.2 (LAH4, VG16KRKP, Trpzip2, Ex-4-Tc5bQR, VR18)."""
    got = dz.load_designed()
    for key in [("6886", "1"), ("16333", "1"), ("36044", "1"), ("36265", "1"),
                ("36266", "1"), ("52993", "1"), ("52579", "1"), ("36724", "1")]:  # fmt: skip
        assert key in got, key
    exceptions = dz.load_exceptions()
    assert set(exceptions) == {"16877_1_2_2", "18506_1_1_1"}
    assert {e.reason for e in exceptions.values()} == {"class_undecided"}


def test_the_v042_release_has_no_other_inconsistent_sequence():
    """Every class split of v0.4.2 is fixed by the list or an exception."""
    from trizod import paths as tpaths

    parquet = (
        tpaths.data_root() / "data/release/trizod-dataset-v0.4.2/trizod_dataset.parquet"
    )
    if not parquet.is_file():
        pytest.skip(f"no v0.4.2 release at {parquet}")
    pq = pytest.importorskip("pyarrow.parquet")
    designed = dz.load_designed()
    rows = []
    for r in pq.read_table(
        parquet, columns=["id", "entry_id", "entity_id", "sequence"]
    ).to_pylist():
        d = designed.get((str(r["entry_id"]), str(r["entity_id"])))
        rows.append({**r, "design_class": d.design_class if d else None})
    assert dz.inconsistent_sequences(rows) == {}


def test_an_unknown_exception_reason_is_rejected(tmp_path):
    path = tmp_path / "x.tsv"
    path.write_text("chain_id\treason\tnote\tdate\n1_1_1_1\tugly\t-\t2030\n")
    with pytest.raises(ValueError, match="ugly"):
        dz.load_exceptions(path)
