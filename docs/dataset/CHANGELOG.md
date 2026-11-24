# TriZOD dataset changelog

<!-- Template: `trizod dataset finalize` renders it with this build's counts
into the deposit's CHANGELOG.md, which is also pasted into the Zenodo version
notes. Every placeholder in double braces is filled from the release; type no
counts of the current release into this file. The only other version it
compares with is the previous published one (its counts come from
finalize.PREVIOUS); the changes of earlier versions are in their own deposits.
The known-issue paragraphs come from trizod.dataset.known_issues (finalize
--pkl-dir, --construct-caveats with --xref-sources, --ionic-drivers, and
docs/dataset/known_issues_reviewed.tsv) and trizod.dataset.residual_similarity;
a missing input renders as "not assessed". -->

## v{{version}}

Against **v{{previous_version}}** (Zenodo, {{previous_version_date}}), the
previous published version. The main change is the test-set policy below: the
chains v{{previous_version}} held out but no longer tested on are ordinary
chains now, so the training sets change slightly. Two annotation columns flag
designed proteins (see Columns). Numbers computed on a
v{{previous_version}} training set do not carry over; retrain.

### Test set: {{test_set_label}}

- **The v{{previous_version}} test set, as a fixed list.** {{test_set_name}} is
  exactly the 400 chains that formed the test set (`split == "test_trizod"`)
  of v{{previous_version}}, matched by sequence. It never shrinks silently: a
  chain that no longer qualifies (it leaves the strict tier, meets the leakage
  rule against CheZOD117, or nearly duplicates another test chain) stops the
  build, and any change to the list is a new test-set version.
- **No retired chains.** v{{previous_version}} also held 52 pinned chains it no
  longer tested on (`split == "test_retired"`, reason in `retired_reason`) and
  kept them and their homologues out of training as leakage targets. They are
  ordinary chains now: each goes through the tier, deduplication and leakage
  rules like any other chain, and none of them is a leakage target, so they
  and chains similar only to them can be training chains. The leakage targets
  are {{test_set_name}} and CheZOD117 (its released chains and the 117
  original sequences), nothing else.
- **Shared constructs.** {{shared_constructs}}.
- **Resampling unit.** Test chains are not independent: {{test_components}};
  resample components for confidence intervals.

### Tiers and training sets

{{changelog_tier_table}}

### Columns: {{n_columns_previous}} → {{n_columns}}

- **Added:** `design_class` (`de_novo` / `redesigned` / null) and
  `is_designed`, joined per BMRB entity from the hand-curated list
  `trizod/dataset/data/designed_entities.tsv`. Annotation only: no tier, split
  or label changes.
- **Removed:** `retired_reason`, with the split value `test_retired` and the
  Parquet metadata `test_retired_semantics`; the metadata `test_set` no longer
  counts set-aside chains (`retired_split`, `n_retired`, `retired_by_reason`).

### Files

- `test/TriZOD_test_retired.fasta` is gone, and
  `test/TriZOD_test_set_labels.tsv` has no `status` and `reason` columns.
- `crosswalk/` reports an earlier test chain with its split in this release
  (no status `retired`) and lists the v{{previous_version}} test set too.
- `udonpred/export_summary.json` has no `train_equal_to_retired_sequences`,
  `disorder_trizod.summary.json` no `n_retired`.

### Snapshot and licence

BMRB snapshot `{{snapshot_name}}` ({{snapshot_n_entries}} entries). Data:
{{data_license}}; code: {{code_license}}. {{bmrb_acknowledgement}}

### Known issues

`known_issues.tsv` lists every affected chain, one row per chain and issue
(`chain_id`, `issue`, `evidence`; {{n_known_issues}} rows: {{known_issue_counts}}).
In short:

- **Sample metadata.** {{ph_scale_summary}} {{temperature_summary}}
  {{pressure_unit_summary}} {{ionic_drivers}} The unfiltered tier has no
  pressure ceiling.
- **Flags**: `membrane_mimetic_sample` is false also where no sample component
  could be read; `high_pressure` is null, not false, where no pressure was
  recorded (filter with `high_pressure IS NOT TRUE`). Membrane-mimetic recall
  is limited to what the deposition states: the gaps the rule cannot see
  (detergents outside the class table, a detergent named only in text or a
  chain name, integral membrane proteins with no mimetic deposited) are
  reviewed overrides; chains reviewed and left unflagged are
  `membrane_mimetic_reviewed_not_listed`, the known false positive 34151_1_1_1
  is `membrane_class_false_positive`. LPS micelles and bilayers count as
  membrane mimetics.
- **CheZOD117.** {{chezod117_conditions}}
- **Labels**: a residue with shifts can be unscored (mask on `mask`, not on
  `k`); a residue with k < 10 is less reproducible; {{few_scored_training}}.
- **Sample and construct.** {{construct_caveats}}
- **Reviewed chains.** {{reviewed_issues}}
- **Residual similarity**: homology is controlled at the searched rule, not
  eliminated. {{remote_homologs}}. {{shared_accessions}}. Resampling unit:
  {{test_components}}. {{residual_similarity}}.
- **Shift table**: a few shift keys repeat, the same value under two
  ambiguity codes or a partial-occupancy pair with two values; the
  `trizod_shifts.parquet` metadata (`key_uniqueness`, `counts`) names them.

## Earlier versions

The changes of v{{previous_version}} and of every earlier version are in the
`CHANGELOG.md` of that version's Zenodo record (all versions: concept DOI
{{concept_doi}}).
