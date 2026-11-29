# Chain-table schema for v0.4.1: best-practice revision (proposal)

Status: implemented 29 Nov 2026 as **87 → 81** (v3). The data of every kept
column stay byte-identical.

**v3.** The paper reads `total_bbshifts`, `bbshift_positions_post` and
`bbshift_types_post` (Fig. 1b example selection, Figs. 3 and S12, a Methods
number), so they stay too. Removed in 0.4.1: `exp_method`, `label_tier`,
`high_pressure`, `quality`, `n_entity_assembly_rows`, `is_designed`. The
original proposal (87 → 69) follows.

**v2.** The live trizoddb site reads `has_metal`, `sequence_group_size` and the
seven `off_<atom>_sigma` columns by name, and its Parquet reader fails on a
missing column; the site fix (PR DavidWagemann/trizoddb#1) is not merged. These
9 stay in 0.4.1 and can go in a later version once the site derives them. The
other 9 below go now (nobody reads them).

## Principles

1. **One table per observational unit** (tidy data): `trizod_dataset.parquet`,
   one row per chain; `trizod_shifts.parquet`, one row per shift. Unchanged.
2. **Each fact once.** A column that another column determines exactly goes,
   unless it is a cheap scalar summary of a list column that lets a reader
   filter without loading the list (`length`, `n_scored`).
3. **No build internals.** Values that only steered the build (ranking scores,
   parser counts, filter inputs) go; the Methods describe the rules.
4. **Flat columns, stable names.** No structs (range reads in trizoddb, plain
   filtering in pandas and SQL); no renames of kept columns (v0.4.0 users and
   trizoddb read by name).
5. **Order by use:** identity, sequence and labels, splits, conditions and
   sample state, flags, offsets, composition, cross-references.

## Drop 18 columns: 87 → 69

Each was checked on all 17,403 rows of the release.

| Column(s) | Why it goes | Recompute |
|---|---|---|
| `off_<atom>_sigma` (7) | `= (total_off_<atom>_ppm − lacs_off_<atom>_ppm) / σ_atom`, σ_atom the POTENCI RMSD in the metadata (max difference 3e-5 σ, same nulls) | `trizod.offsets` helper |
| `is_designed` | `= design_class is not null` | `df.design_class.notna()` |
| `sequence_group_size` | rows per `sequence_group` | `df.groupby("sequence_group").id.transform("size")` |
| `high_pressure` | `= pressure_bar ≥ 400` (null where `pressure_bar` is null) | `df.pressure_bar.ge(400)` |
| `has_metal` | `= has_metal_ion or has_metal_cofactor` | |
| `label_tier` | always `strict` on test chains, null elsewhere | |
| `exp_method` | always NMR (two spellings) | |
| `quality` | the score that picked cluster representatives (rule in Methods) | |
| `n_entity_assembly_rows` | a parser row count | |
| `total_bbshifts`, `bbshift_positions_post`, `bbshift_types_post` | shift counts the tier filters used; `k`, `mask` and the shift table hold the information | from `trizod_shifts.parquet` |

## Keep (69)

- Identity and source (8): `id`, `entry_id`, `entity_id`, `entity_assem_id`,
  `st_id`, `entity_name`, `citation_title`, `citation_doi`
- Sequence and labels (7): `sequence`, `length`, `gscores`, `zscores`, `k`,
  `mask`, `n_scored`
- Splits and test sets (9): `split`, `train_tier`, `pool_tier`, `cluster_repr`,
  `label_tier_source`, `test_component`, `chezod117_overlap`,
  `chezod1325_overlap`, `chezod1174_overlap`
- Conditions and sample state (11): `exp_method_subtype`, `ph`, `temperature`,
  `temperature_placeholder`, `ionic_strength`, `pressure_bar`,
  `physical_state`, `cosolvent_evidence`, `sample_state_evidence`,
  `membrane_mimetic`, `membrane_mimetic_sample`
- Offsets, ppm (14): `lacs_off_<atom>_ppm`, `total_off_<atom>_ppm` for C, CA,
  CB, H, HA, HB, N
- Assembly and ligands (14): `n_entities`, `n_copies`, `multi_protein_assembly`,
  `is_bound`, `has_non_polymer`, `has_nucleic`, `has_metal_ion`,
  `has_metal_cofactor`, `has_water`, `has_other_ligand`,
  `has_conformational_isomer`, `metal_comp_ids`, `ligand_comp_ids`,
  `ligand_names`
- Cross-references, replicates and design (6): `xrefs`, `uniprot_ids`,
  `uniprot_source`, `pdb_ids`, `sequence_group`, `design_class`

## Not chosen

- **Structs** (`offsets`, `composition`): fewer top-level columns, but trizoddb
  reads columns by name with range requests, and pandas users filter flat
  columns more easily.
- **A third table** for offsets or composition: one more file for detail most
  users never read.
- **Renames** to unit-suffixed names (`temperature_k`): clearer, but every v0.4.0
  user, trizoddb and the paper scripts read the current names; the units are in
  `columns.md` and the Parquet metadata.

## Effects

- **trizoddb:** compute `sequence_group_size`, `has_metal` and the σ offsets
  client-side (or show ppm only); `length` and `n_scored` stay.
- **Paper:** Table S5 loses the rows; scripts that read dropped columns use the
  recomputation; every number in numbers*.tex is regenerated and must not change.
- **CHANGELOG:** lists the removed columns with their one-line recomputation.
