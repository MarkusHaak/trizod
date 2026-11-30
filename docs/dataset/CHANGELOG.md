# TriZOD dataset changelog

<!-- Template: `trizod dataset finalize` renders it with this build's counts into
the deposit's CHANGELOG.md, also pasted into the Zenodo version notes. Changes
since the previous published version only (its counts: finalize.PREVIOUS); type
no counts of this release. Keep it short. -->

## v{{version}}

Changes since v{{previous_version}} ({{previous_version_date}}). Retrain models
trained on v{{previous_version}}.

- **Test set:** the {{test_set_name}} is the {{n_test_previous}} test chains of
  v{{previous_version}}, now a fixed list. The 52 chains v{{previous_version}}
  also held out are ordinary chains now, so the training sets grew slightly:

{{changelog_tier_table}}

- **Columns ({{n_columns_previous}} → {{n_columns}}):** added `design_class`
  (designed proteins) and `test_component` (the test set's resampling unit).
  Removed `retired_reason` and the split `test_retired`, and five columns that
  were constant or build-internal: `exp_method` (always NMR), `label_tier`
  (always strict), `high_pressure` (`pressure_bar ≥ 400`), `quality` (the
  representative ranking score) and `n_entity_assembly_rows`. The columns are
  reordered: identity and conditions first, per-residue lists last.
- **Removed files:** the UdonPred and SETH-format views (`trizod dataset
  export-jsonl` makes the JSONL), the `test/` files (now Parquet rows),
  `CITATION.cff` and `zenodo.json`.
- **Layout:** 11 files instead of 21; the build record is in
  `{{provenance_archive}}`.
- **Known issues:** `known_issues.tsv`, {{n_known_issues}} rows. {{not_assessed}}

Data {{data_license}}, code {{code_license}}.
