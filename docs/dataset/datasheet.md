# TriZOD v{{version}}: datasheet

<!-- Template: `trizod dataset finalize` renders it into the deposit's
datasheet.md with this build's counts, and croissant.json takes its Responsible-AI
fields from sections 2-8 (keep the numbered headings and the bold lead words
Source., Score, Cuts on G, Raw data., Intended., Is anything confidential). Every
placeholder in double braces is filled from the release; do not type counts into
this file. -->

Answers to the datasheet questions of Gebru et al. (2021). The README covers
tiers, splits and evaluation; the paper and `docs/dataset/dataset-construction.md`
of {{repository}} give the methods.

## 1. Motivation

TriZOD gives sequence-based disorder predictors a large residue-level target
measured in solution, with stated quality tiers and test sets held out at a
stated homology level. The TriZOD authors made it at the Technical University of
Munich and Helmholtz Munich.

## 2. Composition

- {{n_rows}} protein chains, one per BMRB shift list and entity: the sequence
  and, per residue, the G-score (the label), the CheZOD Z-score, the shift count
  `k` and `mask`; sample conditions, rule flags, re-referencing offsets, assembly
  composition, UniProt and PDB links, design flags, tier and split (test sets:
  the {{test_set_name}} and CheZOD117).
  `trizod_shifts.parquet` holds the {{n_shifts}} shifts of {{n_shift_chains}}
  chains.
- Class balance per split (the unrounded table is
  `provenance/class_balance.tsv`):

{{class_balance_table}}

  {{class_balance_notes}}

- **Is anything confidential or about people?** No. The data describe proteins.

## 3. Collection

- **Source.** BMRB NMR-STAR entries, snapshot `{{snapshot_name}}`
  ({{snapshot_n_entries}} entries, retrieved {{snapshot_retrieved}}).
  `provenance/bmrb_files.sha256` holds the SHA-256 of every entry file read, as
  the BMRB has no versioned access to single entries. UniProt and PDB links also
  use three dated files (the BMRB–PDB match list, wwPDB SEQRES and SIFTS),
  pinned by SHA-256 in the Parquet metadata `xref_sources`.
- The depositors of each entry measured its shifts (`citation_title`,
  `citation_doi`).

## 4. Preprocessing and labels

1. **Parse** every entry and read the sample conditions of its shift list.
2. **Filter** per tier on temperature, pH and ionic strength, backbone-shift
   coverage, residue types, method and sample state. Four condition rules add
   to this: tolerant and stricter tiers exclude pressures of 400 bar or more,
   moderate and strict exclude membrane mimetics, strict caps the ionic strength
   at 0.5 M, and a deposited 273 K is read as not deposited.
3. **Re-reference** with LACS, then a POTENCI residual offset.
4. **Score** every residue: Z-score and G-score against POTENCI random-coil
   predictions.
5. **Build the training sets**: remove bound complexes and chains under 20
   residues, keep the best record per sequence, separate training from the test
   sets at {{leakage_rule}}, and keep the best chain per 50 %/80 % cluster.

- **Cuts on G** (table metadata): ordered G < {{cut_ordered}}, disordered
  G ≥ {{cut_disordered}}, confidently disordered G ≥ {{cut_confident}}. They
  are calibrated on {{calibration_set}}; the threshold framework is at commit
  `{{framework_commit}}`.
- **Raw data.** `trizod_shifts.parquet` keeps every deposited shift (`val_ppm`)
  beside the re-referenced one.

## 5. Uses

- **Intended.** Training and testing sequence-based disorder predictors on the
  continuous G-score, choosing cleaner subsets by tier, and analyses of
  re-referenced shifts.
- **Not intended.** A structural ground truth for single residues: G summarises
  the solution ensemble under the deposited conditions.

## 6. Limitations

- Labels inherit errors of the deposited sample metadata. `known_issues.tsv`
  lists the affected chains ({{n_known_issues}} rows).
- Training and test are separated at the leakage rule, not beyond it:
  {{n_remote_homolog_test}} test chains have a remote homologue in training
  (`remote_homolog_profile`), and `provenance/test_residual_similarity.tsv` gives
  each test chain's closest training chain.
- Flags follow what the deposition states. `membrane_mimetic_sample` is false
  also where no sample component could be read, and lipopolysaccharide (LPS)
  micelles and bilayers count as membrane mimetics. `high_pressure` is null where
  no pressure was recorded.
- Offsets come in three units (`columns.md`); never add `off_<atom>_sigma` to
  `lacs_off_<atom>_ppm`.
- Homo-oligomers are kept, and deuterium isotope shifts are not corrected.

## 7. Distribution

Zenodo, concept DOI {{concept_doi}}. Data {{data_license}}; code
{{code_license}}. {{bmrb_acknowledgement}}

## 8. Maintenance

Every version is a new Zenodo record with a CHANGELOG entry. The test set is a
fixed list of {{n_test}} chains, the same since v{{test_set_since}}: a chain that
no longer qualifies stops the build, and the CHANGELOG states any change to the
list. Report errors at {{repository}}/issues.
