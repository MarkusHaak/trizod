# TriZOD dataset changelog

<!-- Template: `trizod dataset finalize` renders it with this build's counts into
the deposit's CHANGELOG.md, also pasted into the Zenodo version notes. Changes
since the previous published version only; type no counts of this release. Keep
it short. A change to the TriZOD test set list must be stated here. -->

## v{{version}}

Changes since v{{previous_version}} ({{previous_version_date}}). G-scores, offsets,
tiers and splits change, so retrain models trained on v{{previous_version}}.

- **{{test_set_name}}** drops `16887_1_1_1` (not strict after the LACS port).
- **Re-referencing:** LACS ports BMRB's MATLAB program, differing only in the
  pH ≥ 4 table at every pH and no fixed N/HN constant.
- **G-scores** are float64, exact at G ≥ {{cut_disordered}} and G ≥
  {{cut_confident}}.
- **Tiers:** 'NMR, 1 STRUCTURE' passes the method rule; entries without an
  experiment list are read; chains with known wrong 13C shifts leave training.
- **Parsing:** unitless ionic strength 0 is not deposited; the sequence follows
  the comp index where the one-letter code disagrees.
- **Shift table:** `val_corrected_ppm` is null where no offset was applied.
- **UniProt:** linked accessions aligned to the chain, unlinked chains
  searched; per-residue `uniprot_positions`.
- **Metadata:** citation, cross-references (SIFTS, author, 'exact' rules),
  membrane, cosolvent and 273 K rules, `n_copies`, `design_class`; scoring and
  chain commits apart; LICENSE.md cites this record's DOI.
- **Calibration** re-run (hetNOE and replicate fixes).
- **Known issues:** `known_issues.tsv`, {{n_known_issues}} rows. {{not_assessed}}

Data {{data_license}}, code {{code_license}}.
