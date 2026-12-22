# TriZOD v{{version}}: datasheet

<!-- Template: `trizod dataset finalize` renders it with this build's counts, and
croissant.json takes its Responsible-AI fields from sections 2-8 (keep the
numbered headings and the bold lead words Source., Score, Cuts on G, Raw data.,
Intended., Is anything confidential). Type no counts. Keep it to one screen. -->

Short answers to the datasheet questions of Gebru et al. (2021). Methods: the
paper and {{repository}}.

## 1. Motivation

A large residue-level disorder target, measured in solution, with quality tiers
and held-out test sets, for sequence-based predictors.

## 2. Composition

- {{n_rows}} protein chains with per-residue G, Z, `k` and `mask`, sample
  conditions, flags, offsets, composition, UniProt/PDB links, tier and split;
  the test sets are the {{test_set_name}} ({{test_set_short_name}}) and
  CheZOD117. {{n_shifts}} shifts in `trizod_shifts.parquet`. Class balance
  per split: `provenance/class_balance.tsv`.
- **Is anything confidential or about people?** No.

## 3. Collection

- **Source.** BMRB snapshot `{{snapshot_name}}` ({{snapshot_n_entries}} entries,
  {{snapshot_retrieved}}); the hash of every entry file is in
  `provenance/bmrb_files.sha256`.

## 4. Preprocessing

1. **Parse** every entry and its sample conditions.
2. **Filter** per tier on conditions, shift coverage, residue types, method and
   sample state.
3. **Re-reference** with LACS, then a POTENCI offset.
4. **Score** every residue against POTENCI random-coil shifts (Z and G).
5. **Split:** drop bound complexes, chains under 20 residues and chains whose
   deposited shifts are known to be wrong (`known_issues.tsv`), separate
   training from the test sets at {{leakage_rule}}, and keep the best chain per
   50 %/80 % cluster.

- **Cuts on G** (table metadata): {{cut_ordered}}, {{cut_disordered}} and
  {{cut_confident}}, calibrated on {{calibration_set}}.
- **Raw data.** The deposited shifts are kept (`val_ppm`).

## 5. Uses

- **Intended.** Training and testing disorder predictors; choosing subsets by
  tier.
- **Not intended.** A structural ground truth for single residues.

## 6. Limitations

- Labels inherit errors of the deposited metadata (`known_issues.tsv`,
  {{n_known_issues}} rows).
- Homology below the leakage rule remains: {{n_remote_homolog_test}} test chains
  have a remote homologue in training (`provenance/test_residual_similarity.tsv`).
- Flags see only what the deposition states; lipopolysaccharide (LPS) micelles
  and bilayers count as membrane mimetics.

## 7. Distribution

Zenodo, concept DOI {{concept_doi}}. Data {{data_license}}, code {{code_license}}.

## 8. Maintenance

Every version is a new Zenodo record. The {{test_set_label}} is a fixed list
of chains; the CHANGELOG states any change.
