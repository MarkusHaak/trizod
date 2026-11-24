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
    "rows, header, match",
    [
        (["1\t1\tnatural\tx\ty"], HEADER, "design_class"),
        (["1\t1\tde_novo\tx\ty", "1\t1\tde_novo\tx\ty"], HEADER, "duplicate"),
        (["1\t1\tde_novo\tx"], HEADER, "expected"),
        ([], "entry_id\tclass", "header"),
    ],
)
def test_malformed_lists_raise(tmp_path, rows, header, match):
    with pytest.raises(ValueError, match=match):
        dz.load_designed(_write(tmp_path, *rows, header=header))


def test_committed_list_loads_and_is_entity_level():
    got = dz.load_designed()
    assert got, "the committed list is empty"
    assert all(k == (v.entry_id, v.entity_id) for k, v in got.items())
    assert {v.design_class for v in got.values()} <= set(dz.DESIGN_CLASSES)
