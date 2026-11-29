# TriZOD dataset changelog

<!-- Template: `trizod dataset finalize` renders it with this build's counts
into the deposit's CHANGELOG.md, which is also pasted into the Zenodo version
notes. Every placeholder in double braces is filled from the release; type no
counts of the current release into this file. It compares with the previous
published version only (its counts come from finalize.PREVIOUS); earlier
versions are described in their own records. Changes only: the per-chain known
issues are in known_issues.tsv. -->

## v{{version}}

Against **v{{previous_version}}** (Zenodo, {{previous_version_date}}), the
previous published version. The training sets changed slightly, so models
trained on v{{previous_version}} should be retrained.

### Changed

- **Test set.** The {{test_set_name}} is exactly the {{n_test_previous}} chains
  that formed the test set of v{{previous_version}}, now a fixed list. A chain
  that no longer qualifies stops the build, and a change to the list will be
  stated here. The leakage targets are the {{test_set_name}} and CheZOD117,
  nothing else.
- **Training sets.** The 52 chains v{{previous_version}} held out without testing
  on them are ordinary chains now, so they and their homologues can be training
  chains:

{{changelog_tier_table}}

- **Layout.** The deposit has 11 files instead of 21. The test sets are rows of
  the Parquet, the build record is in `{{provenance_archive}}`, and the README,
  datasheet and column dictionary are shorter.

### Added

- Columns {{n_columns_previous}} → {{n_columns}}: `design_class` (`de_novo`,
  `redesigned` or null) and `is_designed`, from a hand-curated list per BMRB
  entity, and `test_component`, the homology component of each test chain (the
  unit to resample). They change no tier, split or label.

### Removed

- The column `retired_reason`, the split value `test_retired` and
  `test/TriZOD_test_retired.fasta`.
- The `test/` folder: the test FASTAs repeat rows of the Parquet, the
  components are the column `test_component`, and the pin record and the
  CheZOD117 sequences moved to `provenance/test_set/`.
- The UdonPred JSONL view and the SETH/ODiNPred-style FASTA
  (`udonpred/`, `disorder_trizod.fasta`): `trizod dataset export-jsonl` makes the
  JSONL from the Parquet.
- `CITATION.cff` and `zenodo.json`: the Zenodo record holds the citation and the
  metadata.

### Known issues

`known_issues.tsv` lists {{n_known_issues}} rows, one per chain and issue:
{{known_issue_counts}}. {{not_assessed}}

BMRB snapshot `{{snapshot_name}}` ({{snapshot_n_entries}} entries). Data
{{data_license}}; code {{code_license}}. {{bmrb_acknowledgement}}
