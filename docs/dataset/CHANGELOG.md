# TriZOD dataset changelog

<!-- Template: `trizod dataset finalize` renders it with this build's counts into
the deposit's CHANGELOG.md, also pasted into the Zenodo version notes. Changes
since the previous published version only (its counts: finalize.PREVIOUS); type
no counts of this release. Keep it short. -->

## v{{version}}

Changes since v{{previous_version}} ({{previous_version_date}}): only the
far-outlier flag of `trizod_shifts.parquet`. G-scores, masks, tiers, splits and
the {{test_set_name}} are the same, so models trained on the labels need no
retraining.

- **Far-outlier flag:** `mad_z` is now in units of the scaled median absolute
  deviation (1.4826 × MAD), and `is_far_outlier` applies the same limits to it
  (8 for C, CA and N, 12 for CB). v{{previous_version}} used the raw MAD and so
  flagged more: {{n_far_outliers_previous}} shifts in
  {{n_far_outlier_chains_previous}} chains, now {{n_far_outliers}} in
  {{n_far_outlier_chains}}. Multiply `mad_z` by 1.4826 for the earlier values.
- **Authors:** ORCID iD and affiliation of Sandro Kuppel updated.
- **Known issues:** `known_issues.tsv`, {{n_known_issues}} rows. {{not_assessed}}

Data {{data_license}}, code {{code_license}}.
