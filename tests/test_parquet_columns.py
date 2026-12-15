"""The Parquet deliverable must carry every column its producers emit.

The Zenodo deposit *is* ``trizod_dataset.parquet``, but until now its column
list was hand-maintained in ``scripts/build_parquet_dataset.py`` while the
columns were produced somewhere else entirely — ``output_dataset()`` for the
per-chain metadata, ``detect_bound()`` for the composition labels. Nothing tied
the two together, so the C1b/C3/C4 annotations were emitted into
``scores.json`` / ``_composition_cache.csv`` and then quietly dropped one step
before the artefact anyone downloads.

These tests close that gap: they read the column list from the *producers* and
assert the builder carries it. A new annotation upstream now fails here instead
of silently never shipping.
"""

import itertools
import json
import re

import pytest

from trizod.bmrb.bmrb import HIGH_PRESSURE_BAR, EntityAssemblyRow
from trizod.dataset import composition as comp
from trizod.dataset.designed import DesignedEntity
from trizod.offsets import (
    lacs_off_ppm_col,
    off_sigma_col,
    total_off_ppm_col,
    total_offset_ppm,
)

from ._release_fixtures import load_builder
from ._stubs import emit_scores_json, scored_frame, stub_entry

builder = load_builder()

SCORE_TYPES = ["zscores", "gscores"]

#: The 28 non-offset columns published in v0.3.0, in their v0.3.0 order, with
#: their Arrow types. Pinned literally as a historical record: consumers of the
#: deposit read these by name, so a kept one is never renamed or retyped. Since
#: v0.4.1 the order is RELEASE_ORDER (not append-only), and a documented set is
#: removed (REMOVED_IN_V041).
PUBLISHED_V030_HEAD = [
    ("id", "string"),
    ("entry_id", "string"),
    ("entity_id", "string"),
    ("entity_assem_id", "string"),
    ("st_id", "string"),
    ("entity_name", "string"),
    ("sequence", "string"),
    ("length", "int32"),
    ("gscores", "list<float32>"),
    ("zscores", "list<float32>"),
    ("k", "list<int32>"),
    ("mask", "list<bool>"),
    ("n_scored", "int32"),
    ("split", "string"),
    ("train_tier", "string"),
    ("pool_tier", "string"),
    ("cluster_repr", "string"),
    ("quality", "float64"),
    ("exp_method", "string"),
    ("exp_method_subtype", "string"),
    ("ph", "float32"),
    ("temperature", "float32"),
    ("ionic_strength", "float32"),
    ("total_bbshifts", "int32"),
    ("bbshift_positions_post", "int32"),
    ("bbshift_types_post", "int32"),
    ("citation_title", "string"),
    ("citation_doi", "string"),
]

#: The one exception to "never renamed": the offset columns v0.3.0 shipped as
#: ``off_<a>`` / ``lacs_off_<a>`` were renamed for unit safety, because the two
#: are NOT in the same unit and nothing in the old names said so. ``off_<a>`` is
#: a multiple of the per-atom POTENCI RMSD, ``lacs_off_<a>`` is ppm, and adding
#: them together is an error of tens of ppm. The mapping is pinned here so the
#: break is explicit and a consumer can migrate mechanically.
OFFSET_RENAMED_2026_08 = {
    **{f"off_{a}": f"off_{a}_sigma" for a in builder.BACKBONE},
    **{f"lacs_off_{a}": f"lacs_off_{a}_ppm" for a in builder.BACKBONE},
}

#: ...and the ppm total each pair collapses to, appended beside them so nobody
#: has to do the sigma->ppm arithmetic downstream.
OFFSET_APPENDED_2026_08 = [(f"total_off_{a}_ppm", "float64") for a in builder.BACKBONE]

#: The 42 columns of v0.3.0 under their v0.3.0 names (offsets before the
#: 2026-08 rename).
PUBLISHED_V030 = [
    *PUBLISHED_V030_HEAD,
    *[(f"off_{a}", "float32") for a in builder.BACKBONE],
    *[(f"lacs_off_{a}", "float32") for a in builder.BACKBONE],
]

#: Columns deliberately removed from the chain table in the v0.4.1 schema
#: revision, with the reason and where the information still is. The upstream
#: build (scores.json, the composition cache, the test FASTA header) still
#: carries them; only the Parquet does not.
REMOVED_IN_V041 = {
    "exp_method": "constant (NMR) in the release: the method filter selected it",
    "quality": "build-internal ranking score of the cluster representatives",
    "label_tier": "always 'strict' on test_trizod rows (resolved against strict)",
    "high_pressure": "= pressure_bar >= 400 (null where pressure_bar is null)",
    "n_entity_assembly_rows": "a parser row count; n_copies holds stoichiometry",
    "is_designed": "= design_class IS NOT NULL",
}

#: Columns whose Arrow type changed on purpose, with the version and the reason.
RETYPED = {
    # v0.4.3: G is scored to 4 decimals; as float32, 0.35 and 0.70 read below
    # the cut in any float64 comparison (review bug38)
    "gscores": ("list<float64>", "0.4.3"),
}

#: ``detect_bound()`` keys the classifier emits but the Parquet does not carry.
COMPOSITION_NOT_CARRIED = frozenset({"n_entity_assembly_rows"})

#: The release's column count (v0.4.0 shipped 85, v0.4.1 and v0.4.2 81; v0.4.3
#: adds uniprot_identity, uniprot_coverage and uniprot_positions; the next
#: version adds ph_imputed, temperature_imputed and ionic_strength_imputed).
RELEASE_COLUMN_COUNT = 87

#: Read first, together, by a browser index (trizoddb range requests).
BROWSER_INDEX_COLUMNS = [
    "id",
    "entry_id",
    "entity_name",
    "uniprot_ids",
    "split",
    "train_tier",
    "sequence_group",
]

#: The large per-residue lists (and the xref structs), last in the file.
PER_RESIDUE_TAIL = ["sequence", "gscores", "zscores", "k", "mask", "xrefs"]


# --------------------------------------------------------------------------- #
# scores.json -> Parquet
# --------------------------------------------------------------------------- #


def _emit_scores_json(tmp_path):
    try:
        return emit_scores_json(scored_frame(), tmp_path, SCORE_TYPES)
    except KeyError as exc:
        pytest.fail(
            f"output_dataset() reads a column this test does not stub: {exc}. "
            "Add it to SCORED_ROW in tests/_stubs.py AND to COLUMNS in "
            "scripts/build_parquet_dataset.py — an emitted column that the "
            "Parquet builder does not carry never reaches the deposit."
        )


def test_parquet_carries_every_scores_json_column(tmp_path):
    """Every key ``output_dataset`` writes must map to a Parquet column."""
    records = _emit_scores_json(tmp_path)
    assert len(records) == 1
    uncarried = (
        set(records[0]) - builder.SCORES_JSON_SOURCES - builder.SCORES_JSON_NOT_CARRIED
    )
    assert not uncarried, (
        f"scores.json emits {sorted(uncarried)}, which scripts/"
        "build_parquet_dataset.py does not carry into the Parquet deposit. "
        "Add a Column(..., origin='scores') for each, or list it in "
        "SCORES_JSON_NOT_CARRIED with a reason."
    )


def test_declared_scores_sources_are_actually_emitted(tmp_path):
    """...and nothing declared may be a phantom key that is never written."""
    emitted = set(_emit_scores_json(tmp_path)[0])
    assert emitted >= builder.SCORES_JSON_SOURCES, sorted(
        builder.SCORES_JSON_SOURCES - emitted
    )


@pytest.mark.parametrize(
    "key",
    [
        "physical_state",
        "cosolvent_evidence",
        "sample_state_evidence",
        "membrane_mimetic",
    ],
)
def test_sample_state_annotations_reach_the_parquet(key):
    """Regression pin for the defect: these four stopped at scores.json."""
    assert key in builder.SCORES_JSON_SOURCES


def _column(name):
    (col,) = [c for c in builder.COLUMNS if c.name == name]
    return col


def test_pressure_bar_is_in_the_contract():
    """Sample pressure in bar, float32 like ph/temperature, and read from the
    scores.json key of the same name."""
    col = _column("pressure_bar")
    assert (col.name, col.arrow, col.origin, col.source) == (
        "pressure_bar",
        "float32",
        "scores",
        "pressure_bar",
    )
    assert "pressure_bar" in builder.SCORES_JSON_SOURCES


def test_label_tier_source_is_a_derived_column():
    """The tier whose scores.json record supplied the row's labels and offsets
    (audit I-01): a derived string."""
    col = _column("label_tier_source")
    assert (col.name, col.arrow, col.origin) == (
        "label_tier_source",
        "string",
        "derived",
    )


#: UniProt / PDB cross-references (2026-11-13).
XREF_COLUMNS = [
    ("xrefs", "list<xref>"),
    ("uniprot_ids", "list<string>"),
    ("uniprot_source", "string"),
    ("pdb_ids", "list<string>"),
]


def test_xref_columns_are_declared_with_their_types():
    declared = [(c.name, c.arrow) for c in builder.COLUMNS]
    for column in XREF_COLUMNS:
        assert column in declared, column


#: Tier-rule provenance (2026-11): one flag per condition rule that is not
#: already a plain condition column (the pressure rule reads pressure_bar).
TIER_RULE_COLUMNS = [
    ("membrane_mimetic_sample", "bool", "membrane_mimetic_sample"),
    ("temperature_placeholder", "bool", "temperature_placeholder"),
]


def test_tier_rule_columns_are_copied_from_scores_json():
    for name, arrow, source in TIER_RULE_COLUMNS:
        col = _column(name)
        assert (col.arrow, col.origin, col.source) == (arrow, "scores", source)
        assert source in builder.SCORES_JSON_SOURCES


def test_tier_rule_columns_are_copied_and_the_pressure_rule_is_recoverable(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record(
                "12345",
                "12345_1_1_1",
                membrane_mimetic_sample=True,
                temperature_placeholder=True,
                pressure_bar=2500.0,
            ),
            _record(
                "23456",
                "23456_1_1_1",
                membrane_mimetic_sample=False,
                temperature_placeholder=False,
                pressure_bar=399.9,
            ),
            _record("34567", "34567_1_1_1", pressure_bar=400.0),
            _record("99999", "99999_1_1_1", pressure_bar=None),  # not recorded
        ],
    )
    cols = builder.collect_columns(bundle, None)
    assert cols["membrane_mimetic_sample"][:2] == [True, False]
    assert cols["temperature_placeholder"][:2] == [True, False]
    # absent keys (a scores.json from before the rules) stay null, never False
    assert cols["membrane_mimetic_sample"][3] is None
    assert cols["temperature_placeholder"][3] is None
    # no high_pressure column: the tier filter's threshold (>= 400 bar) is read
    # off pressure_bar, which keeps the boundary and the unrecorded null
    assert "high_pressure" not in cols
    assert cols["pressure_bar"][:3] == pytest.approx([2500.0, 399.9, 400.0])
    assert cols["pressure_bar"][3] is None
    recovered = [
        None if bar is None else bar >= HIGH_PRESSURE_BAR
        for bar in cols["pressure_bar"]
    ]
    assert recovered == [True, False, True, None]


#: One flag per condition the tiers with default-conditions fill in when it is
#: not deposited: (column, Arrow type, scores.json key, the value column).
IMPUTED_COLUMNS = [
    ("ph_imputed", "bool", "pH_imputed", "ph"),
    ("temperature_imputed", "bool", "temperature_imputed", "temperature"),
    ("ionic_strength_imputed", "bool", "ionic_strength_imputed", "ionic_strength"),
]


def test_imputed_flags_are_copied_from_scores_json():
    for name, arrow, source, _ in IMPUTED_COLUMNS:
        col = _column(name)
        assert (col.arrow, col.origin, col.source) == (arrow, "scores", source)
        assert source in builder.SCORES_JSON_SOURCES


def test_each_imputed_flag_follows_its_condition():
    """Next to the value it qualifies, in the file and in the dictionary."""
    order = list(builder.RELEASE_ORDER)
    (conditions,) = [
        g for t, g in builder.COLUMN_GROUPS if t == "Conditions and sample state"
    ]
    for name, _, _, value in IMPUTED_COLUMNS:
        assert order.index(name) == order.index(value) + 1, name
        assert list(conditions).index(name) == list(conditions).index(value) + 1


def test_imputed_flags_keep_their_values_and_stay_null_when_not_recorded(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record(
                "12345",
                "12345_1_1_1",
                pH_imputed=True,
                temperature_imputed=False,
                ionic_strength_imputed=True,
            ),
            _record(
                "23456",
                "23456_1_1_1",
                pH_imputed=False,
                temperature_imputed=True,
                ionic_strength_imputed=False,
            ),
            _record("34567", "34567_1_1_1"),  # a scores.json before the flags
        ],
    )
    cols = builder.collect_columns(bundle, None)
    assert cols["ph_imputed"] == [True, False, None]
    assert cols["temperature_imputed"] == [False, True, None]
    assert cols["ionic_strength_imputed"] == [True, False, None]


def test_the_imputed_semantics_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    text = pq.read_schema(sorted_parquet).metadata[b"conditions_imputed_semantics"]
    text = text.decode()
    for name, _, _, _ in IMPUTED_COLUMNS:
        assert name in text
    for default in ("7.0", "298 K", "0.1 M", "273 K", "strict"):
        assert default in text, default


def test_tier_rule_semantics_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    metadata = pq.read_schema(sorted_parquet).metadata
    for key in (
        b"membrane_mimetic_sample_semantics",
        b"temperature_placeholder_semantics",
    ):
        assert metadata[key].decode(), key
    # the pressure rule is stated on pressure_bar itself, not on a derived flag
    assert b"high_pressure_semantics" not in metadata
    pressure = metadata[b"pressure_bar_semantics"].decode()
    assert "400" in pressure and "ambient" in pressure
    assert "high_pressure" not in pressure
    assert b"never filtered" not in metadata[b"pressure_bar_semantics"]
    assert b"annotation only" not in metadata[b"membrane_mimetic_semantics"]


# --------------------------------------------------------------------------- #
# detect_bound() -> Parquet
# --------------------------------------------------------------------------- #


def test_parquet_carries_every_composition_column():
    """Every ``detect_bound()`` label must map to a Parquet column or be
    deliberately not carried, and no Parquet column may claim a composition key
    the classifier never emits."""
    row = EntityAssemblyRow(
        id="1",
        name="stub",
        entity_id="1",
        entity_label="$stub",
        physical_state="native",
        conformational_isomer="no",
        magnetic_equivalence_group="",
        details="",
    )
    emitted = set(comp.detect_bound(stub_entry(assembly_rows=[row])))
    assert emitted - COMPOSITION_NOT_CARRIED == builder.COMPOSITION_SOURCES
    # the not-carried key is still emitted (the cache is unchanged) and removed
    # on purpose, not lost
    assert emitted >= COMPOSITION_NOT_CARRIED
    assert set(REMOVED_IN_V041) >= COMPOSITION_NOT_CARRIED


# --------------------------------------------------------------------------- #
# the published layout: release order, documented removals, one rename
# --------------------------------------------------------------------------- #


def test_the_columns_follow_the_release_order():
    """v0.4.1 fixes the order (RELEASE_ORDER) instead of appending: the
    browser-index columns first, so a range request reads them together, the
    21 offsets next to last, and the large per-residue lists last."""
    names = [c.name for c in builder.COLUMNS]
    assert names == list(builder.RELEASE_ORDER)
    assert names[: len(BROWSER_INDEX_COLUMNS)] == BROWSER_INDEX_COLUMNS
    assert names[-len(PER_RESIDUE_TAIL) :] == PER_RESIDUE_TAIL
    offsets = [
        *(off_sigma_col(a) for a in builder.BACKBONE),
        *(lacs_off_ppm_col(a) for a in builder.BACKBONE),
        *(total_off_ppm_col(a) for a in builder.BACKBONE),
    ]
    assert len(offsets) == 21
    before_tail = len(names) - len(PER_RESIDUE_TAIL)
    assert names[before_tail - len(offsets) : before_tail] == offsets


def test_the_built_file_has_the_release_order(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    assert pq.read_schema(sorted_parquet).names == list(builder.RELEASE_ORDER)


def test_the_removed_columns_are_gone_and_their_information_is_not(sorted_parquet):
    """The six columns of the v0.4.1 schema revision are absent from the
    contract, the dictionary and the file; each is a constant, a build internal,
    or recomputable from a kept column."""
    pq = pytest.importorskip("pyarrow.parquet")
    names = {c.name for c in builder.COLUMNS}
    grouped = {name for _, group in builder.COLUMN_GROUPS for name in group}
    schema = pq.read_schema(sorted_parquet)
    for name in REMOVED_IN_V041:
        assert name not in names, name
        assert name not in builder.COLUMN_DOCS, name
        assert name not in grouped, name
        assert name not in schema.names, name
    # where the information still is
    assert {"pressure_bar", "design_class", "n_copies", "split"} <= names
    assert "exp_method" in builder.SCORES_JSON_NOT_CARRIED
    # their metadata went with them
    metadata = schema.metadata
    assert b"high_pressure_semantics" not in metadata
    assert b"label_tier_semantics" not in metadata
    null = metadata[b"null_semantics"].decode()
    assert not re.search(r"\bquality\b|\blabel_tier\b", null), null
    composition = metadata[b"composition_join"].decode()
    assert "n_entity_assembly_rows" not in composition
    assert "n_copies" in composition


def test_published_v030_columns_survive_except_the_documented_removals():
    """Every v0.3.0 column still ships under its v0.3.0 name and Arrow type,
    except the offsets (renamed 2026-08), the columns removed in v0.4.1 and the
    documented type changes."""
    declared = {c.name: c.arrow for c in builder.COLUMNS}
    expected = {
        OFFSET_RENAMED_2026_08.get(name, name): RETYPED.get(name, (arrow,))[0]
        for name, arrow in PUBLISHED_V030
        if name not in REMOVED_IN_V041
    }
    assert {name: declared.get(name) for name in expected} == expected
    v030 = {name for name, _ in PUBLISHED_V030}
    assert v030 & set(REMOVED_IN_V041) == {"exp_method", "quality"}


def test_the_offset_rename_is_the_only_rename_and_it_is_complete():
    """No v0.3.0 name may survive under its old, unit-ambiguous spelling, and
    every one of them must have a successor. Every other v0.3.0 name that no
    longer ships is a documented removal, not a rename."""
    names = {c.name for c in builder.COLUMNS}
    for old, new in OFFSET_RENAMED_2026_08.items():
        assert old not in names, f"{old} still shipped alongside {new}"
        assert new in names, f"{old} was dropped instead of renamed to {new}"
    gone = {name for name, _ in PUBLISHED_V030} - names
    assert gone - set(REMOVED_IN_V041) == set(OFFSET_RENAMED_2026_08)


def test_total_offset_column_is_appended_for_every_atom():
    """The ppm total is what a consumer actually subtracts; it must ship beside
    the two raw estimates rather than leaving them to combine the units."""
    declared = [(c.name, c.arrow) for c in builder.COLUMNS]
    for column in OFFSET_APPENDED_2026_08:
        assert column in declared, column


def test_column_names_are_unique_and_counted():
    names = [c.name for c in builder.COLUMNS]
    assert len(names) == len(set(names)), "duplicate Parquet column name"
    assert len(names) == RELEASE_COLUMN_COUNT


def test_every_column_declares_a_known_arrow_type():
    """Checked without pyarrow (an optional extra): the token must be known, and
    ``Column.__post_init__`` rejects an unknown one at declaration time."""
    for column in builder.COLUMNS:
        assert column.arrow in builder.ARROW_TYPES, column.name


def test_arrow_schema_matches_the_column_contract():
    pa = pytest.importorskip("pyarrow")
    schema = builder.arrow_schema(pa)
    assert schema.names == [c.name for c in builder.COLUMNS]


# --------------------------------------------------------------------------- #
# joining: composition on entry ID, test-set membership on chain ID, nulls
# --------------------------------------------------------------------------- #

#: The cache's header: every classifier key, carried or not (as on disk).
COMPOSITION_HEADER = [
    "entryID",
    *sorted(builder.COMPOSITION_SOURCES | COMPOSITION_NOT_CARRIED),
]


def _write_bundle(root, *, records, test_trizod_header=None):
    """Minimal bundle: per-tier scores + train/cluster files + test FASTAs.

    Every chain is scored at unfiltered only, so it is ``excluded`` and its row
    is read from the unfiltered record; the stricter tiers' ``scores.json`` are
    present but empty (the builder requires all four).
    """
    for tier in builder.TIER_ORDER:
        scores = root / "scores" / tier
        scores.mkdir(parents=True)
        held = records if tier == "unfiltered" else []
        (scores / "scores.json").write_text("".join(json.dumps(r) + "\n" for r in held))
    for tier in builder.TIER_ORDER:
        tier_dir = root / "train" / tier
        tier_dir.mkdir(parents=True)
        (tier_dir / f"train_{tier}_best.fasta").write_text("")
        (tier_dir / "clusters_best.tsv").write_text(
            "cluster\tmember\tbest_repr\tmember_quality\n"
        )
    test = root / "test"
    test.mkdir(parents=True)
    (test / "CheZOD117_test_set.fasta").write_text("")
    (test / "TriZOD_test_set.fasta").write_text(
        f"{test_trizod_header}\nAAAA\n" if test_trizod_header else ""
    )
    return root


def _record(entry_id, chain_id, **extra):
    rec = {
        "ID": chain_id,
        "entryID": entry_id,
        "stID": "1",
        "entity_assemID": "1",
        "entityID": "1",
        "seq": "AAAA",
        "k": [3, 3, 3, 3],
        "zscores": [1.0, 1.0, None, 1.0],
        "gscores": [0.5, 0.5, None, 0.5],
    }
    rec.update(extra)
    return rec


def _write_composition(path, rows):
    lines = [",".join(COMPOSITION_HEADER)]
    for row in rows:
        lines.append(",".join(str(row.get(k, "")) for k in COMPOSITION_HEADER))
    path.write_text("\n".join(lines) + "\n")
    return path


def _one(cols, name, i=0):
    return cols[name][i]


def test_composition_joins_on_entry_id_and_missing_entries_are_null(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record("12345", "12345_1_1_1"),
            _record("12345", "12345_2_1_1"),  # 2nd chain of the SAME entry
            _record("99999", "99999_1_1_1"),  # no composition record at all
        ],
    )
    csv_path = _write_composition(
        tmp_path / "_composition_cache.csv",
        [
            {
                "entryID": "12345",
                "n_entities": "2",
                "has_non_polymer": "True",
                "has_nucleic": "False",
                "has_metal": "True",
                "has_metal_ion": "True",
                "has_metal_cofactor": "False",
                "has_water": "False",
                "has_other_ligand": "False",
                "metal_comp_ids": "CA;ZN",
                "ligand_comp_ids": "CA;ZN",
                "ligand_names": "",
                "multi_protein_assembly": "False",
                "n_entity_assembly_rows": "2",  # in the cache, not the Parquet
                "n_copies": "2",
                "has_conformational_isomer": "False",
                "is_bound": "True",
            }
        ],
    )
    cols = builder.collect_columns(bundle, csv_path)

    # both chains of entry 12345 carry the entry's composition
    for i in (0, 1):
        assert _one(cols, "has_metal", i) is True
        assert _one(cols, "has_nucleic", i) is False
        assert _one(cols, "n_copies", i) == 2
        assert _one(cols, "metal_comp_ids", i) == ["CA", "ZN"]
        # measured absence -> empty list, not null
        assert _one(cols, "ligand_names", i) == []
    # an entry with no composition row is null everywhere, never False/0
    for name in builder.COMPOSITION_SOURCES:
        assert _one(cols, name, 2) is None, name
    # a cache column the Parquet does not carry is read past, not shipped
    assert not COMPOSITION_NOT_CARRIED & set(cols)


def test_stale_composition_cache_yields_nulls_not_a_crash(tmp_path):
    """The cache on disk predates C3/C4; absent columns must read as null."""
    bundle = _write_bundle(
        tmp_path / "bundle", records=[_record("12345", "12345_1_1_1")]
    )
    csv_path = tmp_path / "old_cache.csv"
    csv_path.write_text("entryID,n_entities,is_bound\n12345,1,False\n")

    cols = builder.collect_columns(bundle, csv_path)
    assert _one(cols, "n_entities") == 1
    assert _one(cols, "is_bound") is False
    assert _one(cols, "n_copies") is None
    assert _one(cols, "ligand_comp_ids") is None
    assert _one(cols, "has_metal") is None


def test_skip_composition_leaves_every_composition_column_null(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle", records=[_record("12345", "12345_1_1_1")]
    )
    cols = builder.collect_columns(bundle, None)
    for name in builder.COMPOSITION_SOURCES:
        assert _one(cols, name) is None, name


def test_the_test_fasta_header_drives_split_membership(tmp_path):
    """The TriZOD test FASTA (whose header still carries ``label_tier=``)
    makes the ``test_trizod`` rows and their ``test_component``; the header's
    label tier is not carried into the Parquet."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[_record("12345", "12345_1_1_1"), _record("99999", "99999_1_1_1")],
        test_trizod_header=">12345_1_1_1 label_tier=tolerant pinned_id=12345_1_1_1",
    )
    cols = builder.collect_columns(bundle, None)
    assert cols["split"] == ["test_trizod", "excluded"]
    # a lone test chain is its own component; a non-test row has none
    assert cols["test_component"] == ["12345_1_1_1", None]
    assert "label_tier" not in cols


def test_a_stray_test_fasta_beside_the_test_set_makes_no_split(tmp_path):
    """Dataset release 0.4.1: no chain is set aside. Only the TriZOD test FASTA
    and CheZOD117 make test rows; any other FASTA under test/ (such as the
    retired-chain file of a v0.4.0 bundle) is not read, and a chain in no
    pool is excluded like any other."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record("12345", "12345_1_1_1"),
            _record("23456", "23456_1_1_1"),
            _record("99999", "99999_1_1_1"),
        ],
        test_trizod_header=">12345_1_1_1 label_tier=strict pinned_id=12345_1_1_1",
    )
    (bundle / "test" / "TriZOD_test_retired.fasta").write_text(
        ">23456_1_1_1 label_tier=moderate pinned_id=23456_1_1_1 reason=not_strict\n"
        "AAAA\n"
    )
    cols = builder.collect_columns(bundle, None)
    assert cols["split"] == ["test_trizod", "excluded", "excluded"]
    assert cols["test_component"] == ["12345_1_1_1", None, None]
    assert "retired_reason" not in cols


def test_the_split_values_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    metadata = pq.read_schema(sorted_parquet).metadata
    assert metadata[b"split_values"] == (
        b"train,redundant,test_chezod117,test_trizod,excluded"
    )
    assert not [k for k, v in metadata.items() if b"test_retired" in v], "retired"
    assert b"test_retired_semantics" not in metadata
    assert "retired_reason" not in pq.read_schema(sorted_parquet).names


def test_a_bare_test_fasta_header_still_makes_a_test_row(tmp_path):
    """A bundle staged before the header carried ``key=value`` tokens: the ID
    alone makes the test row."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[_record("12345", "12345_1_1_1")],
        test_trizod_header=">12345_1_1_1",
    )
    cols = builder.collect_columns(bundle, None)
    assert _one(cols, "split") == "test_trizod"
    assert _one(cols, "test_component") == "12345_1_1_1"


def test_sample_state_columns_are_copied_from_scores_json(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record(
                "12345",
                "12345_1_1_1",
                physical_state="molten globule",
                cosolvent_evidence=True,
                sample_state_evidence="solution",
                membrane_mimetic="SDS;micelle",
            ),
            _record("99999", "99999_1_1_1"),  # keys absent entirely
        ],
    )
    cols = builder.collect_columns(bundle, None)
    assert _one(cols, "physical_state") == "molten globule"
    assert _one(cols, "cosolvent_evidence") is True
    assert _one(cols, "sample_state_evidence") == "solution"
    assert _one(cols, "membrane_mimetic") == "SDS;micelle"
    for name in (
        "physical_state",
        "cosolvent_evidence",
        "sample_state_evidence",
        "membrane_mimetic",
    ):
        assert _one(cols, name, 1) is None, name


def test_pressure_bar_is_copied_and_null_when_unrecorded(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record("12345", "12345_1_1_1", pressure_bar=2500.0),
            _record("23456", "23456_1_1_1", pressure_bar=None),  # NaN -> null
            _record("99999", "99999_1_1_1"),  # key absent: older scores.json
        ],
    )
    cols = builder.collect_columns(bundle, None)
    assert _one(cols, "pressure_bar", 0) == pytest.approx(2500.0)
    assert _one(cols, "pressure_bar", 1) is None
    assert _one(cols, "pressure_bar", 2) is None


def test_pressure_bar_semantics_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    metadata = pq.read_schema(sorted_parquet).metadata
    semantics = metadata[b"pressure_bar_semantics"].decode()
    assert "bar" in semantics and "400" in semantics


def test_label_source_rule_is_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    rule = pq.read_schema(sorted_parquet).metadata[b"label_source"].decode()
    assert "train_tier" in rule and "label_tier_source" in rule


def test_published_columns_still_populate(tmp_path):
    """Reordering and removing columns must not disturb the kept ones' values."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record(
                "12345",
                "12345_1_1_1",
                pH=7.4,
                temperature=298.0,
                ionic_strength=0.15,
                citation_DOI="10.1000/xyz",
                entity_name="test peptide",
                total_bbshifts=12,
            )
        ],
    )
    cols = builder.collect_columns(bundle, None)
    assert _one(cols, "id") == "12345_1_1_1"
    assert _one(cols, "entry_id") == "12345"
    assert _one(cols, "sequence") == "AAAA"
    assert _one(cols, "length") == 4
    assert _one(cols, "mask") == [True, True, False, True]
    assert _one(cols, "n_scored") == 3
    assert _one(cols, "split") == "excluded"
    assert _one(cols, "label_tier_source") == "unfiltered"
    assert _one(cols, "ph") == pytest.approx(7.4)
    assert _one(cols, "citation_doi") == "10.1000/xyz"
    assert _one(cols, "k") == [3, 3, 3, 3]


# --------------------------------------------------------------------------- #
# scalar coercion
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (True, True),
        (False, False),
        ("True", True),
        ("False", False),
        ("true", True),
        (None, None),
        ("", None),
        ("nan", None),
        ("<NA>", None),
        ("maybe", None),
    ],
    # repr keeps the bool True and the text "True" apart in the test IDs
    ids=repr,
)
def test_as_bool_never_invents_false(raw, expected):
    assert builder.as_bool(raw) is expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("CA;ZN", ["CA", "ZN"]),
        ("ZN", ["ZN"]),
        ("", []),  # classified, nothing found
        (None, None),  # not classified
        ("nan", None),
        (["CA"], ["CA"]),
    ],
)
def test_as_str_list_round_trips_the_classifier_join(raw, expected):
    assert builder.as_str_list(raw) == expected


def test_legacy_scores_json_still_builds_and_agrees(tmp_path):
    """A scores.json staged before the rename must still produce the Parquet,
    with the same numbers under the new names — including the ppm total, which
    such a file never carried."""
    legacy = _record("12345", "12345_1_1_1")
    for atom in builder.BACKBONE:
        legacy[f"off_{atom}"] = 0.1
        legacy[f"lacs_off_{atom}"] = 0.2
    bundle = _write_bundle(tmp_path / "bundle", records=[legacy])

    cols = builder.collect_columns(bundle, None)
    for atom in builder.BACKBONE:
        assert _one(cols, off_sigma_col(atom)) == pytest.approx(0.1)
        assert _one(cols, lacs_off_ppm_col(atom)) == pytest.approx(0.2)
        assert _one(cols, total_off_ppm_col(atom)) == pytest.approx(
            total_offset_ppm(atom, 0.2, 0.1)
        )


# --------------------------------------------------------------------------- #
# physical layout: sorted rows in small row groups with statistics
# --------------------------------------------------------------------------- #

#: Out of order on purpose, and with an entry ID that sorts differently as a
#: string ("979" > "12345") than as a number.
_UNSORTED_IDS = [
    "979_1_1_1",
    "12345_2_1_1",
    "10001_1_2_2",
    "12345_1_1_1",
    "10001_1_1_1",
]


@pytest.fixture(scope="module")
def sorted_parquet(tmp_path_factory):
    """The five unsorted chains, built once in row groups of 2."""
    pytest.importorskip("pyarrow")
    root = tmp_path_factory.mktemp("sorted")
    bundle = _write_bundle(
        root / "bundle",
        records=[_record(cid.split("_", 1)[0], cid) for cid in _UNSORTED_IDS],
    )
    out = root / "trizod_dataset.parquet"
    builder.build(bundle, out, None, row_group_size=2)
    return out


def test_rows_are_sorted_by_entry_id_then_id_in_string_order(sorted_parquet):
    """A reader that wants one entry (David's web viewer, over HTTP range
    requests) can only skip row groups if the rows are sorted. ``entry_id`` is a
    string column, so the order is the string order a filter compares with:
    "10001" < "12345" < "979"."""
    pq = pytest.importorskip("pyarrow.parquet")
    got = pq.read_table(sorted_parquet, columns=["entry_id", "id"]).to_pydict()
    assert got["id"] == [
        "10001_1_1_1",
        "10001_1_2_2",
        "12345_1_1_1",
        "12345_2_1_1",
        "979_1_1_1",
    ]
    assert got["entry_id"] == ["10001", "10001", "12345", "12345", "979"]
    sort_order = pq.read_schema(sorted_parquet).metadata[b"sort_order"].decode()
    assert sort_order.startswith("entry_id,id")


def test_row_groups_carry_statistics_that_prune_on_entry_id(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    meta = pq.ParquetFile(sorted_parquet).metadata
    assert meta.num_row_groups == 3
    names = meta.schema.to_arrow_schema().names
    ranges = []
    for i in range(meta.num_row_groups):
        group = meta.row_group(i)
        for name in ("id", "entry_id"):
            stats = group.column(names.index(name)).statistics
            assert stats is not None and stats.has_min_max, (i, name)
        stats = group.column(names.index("entry_id")).statistics
        ranges.append((stats.min, stats.max))
    # ascending and non-overlapping: a filter on entry_id reads one group
    for (_, prev_max), (next_min, _) in itertools.pairwise(ranges):
        assert prev_max <= next_min


def test_the_sort_order_is_declared_in_the_file(sorted_parquet):
    """``sorting_columns`` lets a query engine trust the order without
    scanning; it must name exactly the two sort keys, ascending."""
    pq = pytest.importorskip("pyarrow.parquet")
    meta = pq.ParquetFile(sorted_parquet).metadata
    names = meta.schema.to_arrow_schema().names
    for i in range(meta.num_row_groups):
        declared = meta.row_group(i).sorting_columns
        assert [(names[c.column_index], c.descending) for c in declared] == [
            ("entry_id", False),
            ("id", False),
        ]


def test_the_release_row_group_size_is_david_s_500():
    assert builder.ROW_GROUP_SIZE == 500


# --------------------------------------------------------------------------- #
# UniProt / PDB cross-references, joined on (entry_id, entity_id)
# --------------------------------------------------------------------------- #

_XREF_ENTRY = """\
data_12345

save_entry_information
   _Entry.Sf_category    entry_information
   _Entry.Sf_framecode   entry_information
   _Entry.ID             12345

   loop_
      _Related_entries.Database_name
      _Related_entries.Database_accession_code
      _Related_entries.Relationship
      _Related_entries.Entry_ID

      PDB   1abc   'BMRB Entry Tracking System'   12345
   stop_
save_

save_entity_1
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_1
   _Entity.ID             1

   loop_
      _Entity_db_link.Ordinal
      _Entity_db_link.Author_supplied
      _Entity_db_link.Database_code
      _Entity_db_link.Accession_code
      _Entity_db_link.Seq_query_to_submitted_percent
      _Entity_db_link.Seq_identity
      _Entity_db_link.Entity_ID

      1   no    SP    P01308   100.00   100.00   1
      2   yes   UNP   P04156   .        .        1
   stop_
save_

save_entity_2
   _Entity.Sf_category    entity
   _Entity.Sf_framecode   entity_2
   _Entity.ID             2
save_
"""


@pytest.fixture
def xref_bundle(tmp_path):
    from trizod.bmrb import xrefs

    bmrb = tmp_path / "bmrb"
    (bmrb / "bmr12345").mkdir(parents=True)
    (bmrb / "bmr12345" / "bmr12345_3.str").write_text(_XREF_ENTRY)
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record("12345", "12345_1_1_1", entityID="1"),
            _record("12345", "12345_1_2_2", entityID="2"),
            _record("99999", "99999_1_1_1"),  # not in the snapshot
        ],
    )
    return bundle, xrefs.load_xrefs(bmrb, ["12345", "99999"])


def test_xrefs_join_on_entry_and_entity(xref_bundle):
    bundle, xrefs = xref_bundle
    cols = builder.collect_columns(bundle, None, xrefs=xrefs)
    links = _one(cols, "xrefs", 0)
    assert [(x["db"], x["accession"], x["source"]) for x in links] == [
        ("UniProt", "P04156", "author"),
        ("UniProt", "P01308", "blast"),
        # BMRB IDs <= 15000: the tracking row is "unspecified" (source check X2)
        ("PDB", "1ABC", "unspecified"),
    ]
    assert links[1]["identity"] == 100.0 and links[1]["coverage"] == 100.0
    assert _one(cols, "uniprot_ids", 0) == ["P04156"]
    assert _one(cols, "uniprot_source", 0) == "author"
    assert _one(cols, "pdb_ids", 0) == ["1ABC"]
    # entity 2 has no links of its own, only the entry's PDB entry
    assert [x["accession"] for x in _one(cols, "xrefs", 1)] == ["1ABC"]
    assert _one(cols, "uniprot_ids", 1) == []
    assert _one(cols, "uniprot_source", 1) is None
    assert _one(cols, "pdb_ids", 1) == ["1ABC"]


def test_an_entry_level_author_accession_of_a_complex_is_no_chain_accession(tmp_path):
    """An _Assembly_db_link accession of an entry with two polypeptide entities
    may name the partner: the chain lists it in xrefs, not in uniprot_ids."""
    from trizod.bmrb import xrefs as xr

    link = xr.Xref(
        "UniProt", "O00150", "author", None, None, "Assembly_db_link", "UNP", "O00150"
    )
    bundle = _write_bundle(
        tmp_path / "bundle", records=[_record("12345", "12345_1_1_1")]
    )
    for entities, want in (({"1", "2"}, []), ({"1"}, ["O00150"])):
        entry = xr.EntryXrefs(entry=[link], polypeptide_entities=set(entities))
        cols = builder.collect_columns(bundle, None, xrefs={"12345": entry})
        assert [x["accession"] for x in _one(cols, "xrefs")] == ["O00150"]
        assert _one(cols, "uniprot_ids") == want, entities


def test_xrefs_are_null_not_empty_when_the_entry_was_not_read(xref_bundle):
    bundle, xrefs = xref_bundle
    cols = builder.collect_columns(bundle, None, xrefs=xrefs)
    for name, _ in XREF_COLUMNS:
        assert _one(cols, name, 2) is None, name
    skipped = builder.collect_columns(bundle, None)
    for name, _ in XREF_COLUMNS:
        assert all(v is None for v in skipped[name]), name


def test_xrefs_round_trip_through_parquet(xref_bundle, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    bundle, xrefs = xref_bundle
    out = tmp_path / "x.parquet"
    builder.build(bundle, out, None, xrefs=xrefs, xrefs_snapshot="2026-11-11")
    table = pq.read_table(out)
    (row,) = [r for r in table.to_pylist() if r["id"] == "12345_1_1_1"]
    assert row["uniprot_ids"] == ["P04156"]
    assert [x["source"] for x in row["xrefs"]] == ["author", "blast", "unspecified"]
    meta = table.schema.metadata
    assert b"blast" in meta[b"xrefs_semantics"]
    assert meta[b"xrefs_snapshot"] == b"2026-11-11"


def _write_xref_sources(directory, *, match, seqres, sifts):
    """A dated-source directory with a valid manifest (see test_xref_sources)."""
    import gzip
    import hashlib

    from trizod.bmrb import xref_sources as xs

    directory.mkdir()
    (directory / xs.BMRB_PDB_MATCH).write_text(match)
    with gzip.open(directory / xs.SEQRES, "wt") as fh:
        fh.write(seqres)
    with gzip.open(directory / xs.SIFTS, "wt") as fh:
        fh.write(sifts)
    files = {
        name: {
            "url": f"https://example.org/{name}",
            "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest(),
        }
        for name in (xs.BMRB_PDB_MATCH, xs.SEQRES, xs.SIFTS)
    }
    (directory / xs.MANIFEST).write_text(json.dumps({"files": files}))
    return directory


@pytest.fixture
def external(xref_bundle, tmp_path):
    from trizod.bmrb import xref_sources as xs

    sources = _write_xref_sources(
        tmp_path / "xref_sources",
        # 1ABC is already the snapshot's tracking row; 7XYZ only BMRB knows
        match="12345,1ABC\n12345,7XYZ\n",
        seqres=">1abc_A mol:protein length:4  X\nAAAA\n"
        ">1abc_B mol:protein length:6  Y\nWWWWWW\n",
        sifts="PDB\tCHAIN\tSP_PRIMARY\n1abc\tA\tP0CG48\n1abc\tB\tQ99999\n",
    )
    return xs.ExternalSources.load(sources, ["12345"], extra_pdb_ids=["1ABC"])


def test_external_sources_add_sifts_uniprot_and_matched_pdb_entries(
    xref_bundle, external
):
    bundle, xrefs = xref_bundle
    cols = builder.collect_columns(bundle, None, xrefs=xrefs, external=external)
    # entity 2 has no UniProt link of its own: SIFTS of the matched chain fills it
    links = _one(cols, "xrefs", 1)
    sifts = [x for x in links if x["source"] == "sifts"]
    assert [(x["accession"], x["origin"]) for x in sifts] == [("P0CG48", "sifts")]
    assert sifts[0]["details"] == "1ABC chain A"
    assert _one(cols, "uniprot_ids", 1) == ["P0CG48"]
    assert _one(cols, "uniprot_source", 1) == "sifts"
    # BMRB IDs <= 15000: a match-file-only PDB entry is 'unspecified', and is
    # not added a second time where the snapshot already lists it
    pdb = [(x["accession"], x["source"]) for x in links if x["db"] == "PDB"]
    assert pdb == [("1ABC", "unspecified"), ("7XYZ", "unspecified")]
    # SIFTS does not name entity 1's author accession: both are listed, in one
    # tier, unranked (review 2026-12-02, X3); without external sources the
    # author accession alone is used
    assert _one(cols, "uniprot_ids", 0) == ["P04156", "P0CG48"]
    assert _one(cols, "uniprot_source", 0) == "author"
    # an entry that was not read stays null even with external sources
    assert _one(cols, "xrefs", 2) is None


def test_external_sources_are_recorded_in_the_file(xref_bundle, external, tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    bundle, xrefs = xref_bundle
    out = tmp_path / "x.parquet"
    builder.build(bundle, out, None, xrefs=xrefs, external=external)
    meta = pq.read_schema(out).metadata
    recorded = json.loads(meta[b"xref_sources"])
    assert "adit_nmr_matched_pdb_bmrb_entry_ids.csv" in recorded["files"]
    assert recorded["min_identity"] == 95.0
    builder.build(bundle, out, None, xrefs=xrefs)
    assert b"snapshot only" in pq.read_schema(out).metadata[b"xref_sources"]


# ----------------- CheZOD overlap flags (audit E23/E24)

AUDIT_COLUMNS = [
    ("chezod117_overlap", "bool"),
    ("chezod1325_overlap", "bool"),
    ("chezod1174_overlap", "bool"),
]


def test_the_audit_columns_are_declared_in_order():
    declared = [(c.name, c.arrow) for c in builder.COLUMNS]
    for column in AUDIT_COLUMNS:
        assert column in declared, column
    positions = [declared.index(column) for column in AUDIT_COLUMNS]
    assert positions == sorted(positions)


def test_chezod_overlap_flags_come_from_the_overlap_sets(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[_record("12345", "12345_1_1_1"), _record("23456", "23456_1_1_1")],
    )
    overlaps = {
        "chezod117": {"12345_1_1_1"},
        "chezod1325": {"12345_1_1_1", "23456_1_1_1"},
        "chezod1174": set(),
    }
    cols = builder.collect_columns(bundle, None, chezod_overlaps=overlaps)
    assert cols["chezod117_overlap"] == [True, False]
    assert cols["chezod1325_overlap"] == [True, True]
    assert cols["chezod1174_overlap"] == [False, False]


def test_chezod_overlap_flags_are_null_when_not_computed(tmp_path):
    bundle = _write_bundle(tmp_path / "bundle", records=[_record("1", "1_1_1_1")])
    cols = builder.collect_columns(bundle, None)
    for name in ("chezod117_overlap", "chezod1325_overlap", "chezod1174_overlap"):
        assert cols[name] == [None], name


def test_the_overlap_semantics_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    metadata = pq.read_schema(sorted_parquet).metadata
    text = metadata[b"chezod_overlap_semantics"].decode()
    for word in ("CheZOD117", "CheZOD1325", "CheZOD1174", "80 %", "either"):
        assert word in text, word
    null = " ".join(metadata[b"null_semantics"].decode().split())
    assert "<set>_overlap flags when the overlap was not computed" in null
    assert "test_component for every row but test_trizod" in null
    assert b"20 standard" in metadata[b"sequence_alphabet"]


# ----------------- same-sequence link (sequence_group, 2026-11-17)

SEQUENCE_GROUP_COLUMNS = [
    ("sequence_group", "string"),
    ("sequence_group_size", "int32"),
]
UBIQUITIN = (
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
)


def _seq_record(entry_id, chain_id, seq):
    n = len(seq)
    return _record(
        entry_id,
        chain_id,
        seq=seq,
        k=[3] * n,
        zscores=[1.0] * n,
        gscores=[0.5] * n,
    )


def test_the_sequence_group_columns_are_declared():
    """Both derived; ``sequence_group`` is one of the browser-index columns."""
    for name, arrow in SEQUENCE_GROUP_COLUMNS:
        col = _column(name)
        assert (col.arrow, col.origin) == (arrow, "derived"), name
    assert "sequence_group" in BROWSER_INDEX_COLUMNS


# ----------------- designed proteins (design_class, 2026-11-24)


def test_design_and_test_component_columns_are_derived():
    """The curated design class (its boolean, ``is_designed``, is gone: it was
    ``design_class IS NOT NULL``) and the test set's resampling unit."""
    for name, arrow in (("design_class", "string"), ("test_component", "string")):
        col = _column(name)
        assert (col.arrow, col.origin) == (arrow, "derived"), name
    assert "is_designed" not in {c.name for c in builder.COLUMNS}


def test_design_class_joins_on_entry_and_entity(tmp_path):
    """Entity-level join: a designed entity gets its class, a natural partner in
    the same entry and an unlisted entry get null; "designed" is
    ``design_class`` not null, which no other chain is."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _record("30312", "30312_1_1_1"),
            _record("30312", "30312_1_2_2", entityID="2"),
            _record("12345", "12345_1_1_1"),
        ],
    )
    designed = {("30312", "1"): DesignedEntity("30312", "1", "de_novo", "text", "mini")}
    cols = builder.collect_columns(bundle, None, designed=designed)
    got = dict(zip(cols["id"], cols["design_class"]))
    assert got == {
        "30312_1_1_1": "de_novo",
        "30312_1_2_2": None,
        "12345_1_1_1": None,
    }
    assert [c is not None for c in cols["design_class"]] == [True, False, False]
    assert "is_designed" not in cols


def test_the_build_refuses_one_sequence_with_two_design_classes(tmp_path, monkeypatch):
    """finalize refuses such a Parquet; the build stops before writing it."""
    pytest.importorskip("pyarrow")
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[_record("30312", "30312_1_1_1"), _record("12345", "12345_1_1_1")],
    )
    designed = {("30312", "1"): DesignedEntity("30312", "1", "de_novo", "text", "mini")}
    monkeypatch.setattr(builder, "load_designed", lambda: designed)
    out = tmp_path / "x.parquet"
    with pytest.raises(SystemExit, match="design_class"):
        builder.build(bundle, out, None)
    assert not out.exists()


def test_design_semantics_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    doc = pq.read_schema(sorted_parquet).metadata[b"design_semantics"].decode()
    assert "designed_entities.tsv" in doc and "design_class" in doc


def test_the_sequence_group_id_is_a_function_of_the_sequence_alone():
    """Stable across releases: ``seq-`` + the first 16 hex characters of the
    SHA-256 of the upper-case sequence. Pinned literally, so a change of the
    formula (which would rename every group of every release) fails here."""
    gid = builder.sequence_group_id(UBIQUITIN)
    assert gid == "seq-233b4b0b8c461609"
    assert builder.sequence_group_id("AAAA") == "seq-63c1dd951ffedf6f"
    assert builder.sequence_group_id(UBIQUITIN.lower()) == gid
    assert builder.sequence_group_id(UBIQUITIN[:-1]) != gid
    assert gid.startswith("seq-") and len(gid) == 4 + 16
    int(gid[4:], 16)


def test_identical_sequences_share_a_group_whose_size_counts_them(tmp_path):
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _seq_record("5387", "5387_1_1_1", UBIQUITIN),
            _seq_record("6457", "6457_1_1_1", UBIQUITIN),
            _seq_record("6457", "6457_2_1_1", UBIQUITIN),
            _seq_record("7777", "7777_1_1_1", UBIQUITIN[:-2]),  # a construct
            _seq_record("8888", "8888_1_1_1", "MKVL"),
        ],
    )
    cols = builder.collect_columns(bundle, None)
    groups, sizes = cols["sequence_group"], cols["sequence_group_size"]
    ubq = builder.sequence_group_id(UBIQUITIN)
    assert groups[:3] == [ubq] * 3
    assert sizes == [3, 3, 3, 1, 1]
    assert len(set(groups)) == 3
    assert groups[3] != ubq
    for seq, gid in zip(cols["sequence"], groups):
        assert gid == builder.sequence_group_id(seq)


def test_the_group_does_not_depend_on_the_other_rows(tmp_path):
    """The same sequence gets the same ID whatever else the release holds."""
    one = _write_bundle(
        tmp_path / "one", records=[_seq_record("5387", "5387_1_1_1", UBIQUITIN)]
    )
    two = _write_bundle(
        tmp_path / "two",
        records=[
            _seq_record("9999", "9999_3_1_2", "MKVL"),
            _seq_record("6457", "6457_1_1_1", UBIQUITIN),
        ],
    )
    a = builder.collect_columns(one, None)["sequence_group"]
    b = builder.collect_columns(two, None)["sequence_group"]
    assert a[0] == b[1] == builder.sequence_group_id(UBIQUITIN)


def test_the_group_spans_every_split(tmp_path):
    """A test chain and an identical excluded chain share the group: overlaying
    test against train is the consumer's call, and ``split`` says which is
    which."""
    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[
            _seq_record("12345", "12345_1_1_1", "AAAA"),
            _seq_record("23456", "23456_1_1_1", "AAAA"),
        ],
        test_trizod_header=">12345_1_1_1 label_tier=strict pinned_id=12345_1_1_1",
    )
    cols = builder.collect_columns(bundle, None)
    assert cols["split"] == ["test_trizod", "excluded"]
    assert cols["sequence_group"][0] == cols["sequence_group"][1]
    assert cols["sequence_group_size"] == [2, 2]


def test_a_sequence_group_collision_fails_the_build():
    seqs = ["AAAA", "MKVL", "AAAA"]
    groups = builder.sequence_groups(seqs)
    assert groups["AAAA"] == (builder.sequence_group_id("AAAA"), 2)
    assert groups["MKVL"] == (builder.sequence_group_id("MKVL"), 1)
    with pytest.raises(SystemExit, match="collision"):
        builder.sequence_groups(seqs, group_id=lambda s: "seq-0000000000000000")


def test_the_sequence_group_is_set_on_every_row_of_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    table = pq.read_table(
        sorted_parquet, columns=["sequence", "sequence_group", "sequence_group_size"]
    ).to_pydict()
    assert all(g is not None for g in table["sequence_group"])
    assert all(s is not None for s in table["sequence_group_size"])
    # the five sorted_parquet chains all carry the default sequence "AAAA"
    assert set(table["sequence_group"]) == {builder.sequence_group_id("AAAA")}
    assert table["sequence_group_size"] == [5] * 5


def test_the_sequence_group_semantics_are_declared_in_the_file(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    text = pq.read_schema(sorted_parquet).metadata[b"sequence_group_semantics"].decode()
    for word in (
        "SHA-256",
        "seq-",
        "sequence_group_size",
        "split",
        "uniprot_ids",
        "alignment",
        "groupby",
    ):
        assert word in text, word


# --------------------------------------------------------------------------- #
# review 2026-12: G at a cut, the composition list, atomic write
# --------------------------------------------------------------------------- #


def test_g_at_a_cut_reads_at_or_above_it_in_any_precision(tmp_path):
    """G is scored to 4 decimals, so 0.35 and 0.70 occur. Stored as float64
    they stay >= the cut in a pyarrow (float64) comparison too."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    bundle = _write_bundle(
        tmp_path / "bundle",
        records=[_record("1", "1_1_1_1", gscores=[0.35, 0.7, None, 0.1499])],
    )
    out = tmp_path / "trizod_dataset.parquet"
    builder.build(bundle, out, None)
    g = pq.read_table(out, columns=["gscores"]).column("gscores").combine_chunks()
    assert g.type == pa.list_(pa.float64())
    values = pc.list_flatten(g)
    # the masked residue is NaN, which compares False
    assert pc.greater_equal(values, 0.35).to_pylist() == [True, True, False, False]
    assert pc.greater_equal(values, 0.70).to_pylist() == [False, True, False, False]


def test_composition_join_names_every_composition_column(sorted_parquet):
    pq = pytest.importorskip("pyarrow.parquet")
    text = pq.read_schema(sorted_parquet).metadata[b"composition_join"].decode()
    for col in builder.COLUMNS:
        if col.origin == "composition":
            assert col.name in text, col.name
    assert ".." not in text


def test_an_interrupted_write_keeps_the_earlier_table(tmp_path, monkeypatch):
    """The main table goes to a temporary file first: a failed write leaves an
    earlier file in place and no partial file beside it."""
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as real_pq

    class FailingParquet:
        SortingColumn = real_pq.SortingColumn

        @staticmethod
        def write_table(table, where, **kwargs):
            where.write(b"half")
            raise OSError("disk full")

    monkeypatch.setattr(builder, "import_pyarrow", lambda: (pa, FailingParquet))
    bundle = _write_bundle(tmp_path / "bundle", records=[_record("1", "1_1_1_1")])
    out = tmp_path / "out" / "trizod_dataset.parquet"
    out.parent.mkdir()
    out.write_bytes(b"earlier")
    with pytest.raises(OSError, match="disk full"):
        builder.build(bundle, out, None)
    assert out.read_bytes() == b"earlier"
    assert [p.name for p in out.parent.iterdir()] == [out.name]
