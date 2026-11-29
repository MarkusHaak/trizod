# TriZOD v{{version}}: protein disorder labels from NMR chemical shifts

<!-- Template: `trizod dataset finalize` renders it into the deposit's README.md
with this build's counts. Every placeholder in double braces is filled from the
release; do not type counts into this file. Keep it short: details belong in
columns.md, datasheet.md, the paper and the code repository. -->

TriZOD turns the protein NMR backbone chemical shifts of the BMRB into
per-residue disorder labels for machine learning. Each of the {{n_rows}} scored
protein chains has a continuous G-score per residue (0 ordered, 1 disordered),
its sample conditions, four nested quality tiers and a split. The test sets are
rows of the same table.

Data {{data_license}}; code {{code_license}}, {{repository}}. Cite the DOI of
this record (all versions: {{concept_doi}}). {{bmrb_acknowledgement}}

## Files

| File | Content |
|---|---|
| `trizod_dataset.parquet` | **The dataset**: one row per chain, {{n_columns}} columns, test sets included |
| `trizod_shifts.parquet` | Every assigned shift, raw and re-referenced ({{n_shifts}} rows); joins on `id` |
| `columns.md` | What each column means |
| `known_issues.tsv` | Chains with a known issue, with the evidence ({{n_known_issues}} rows) |
| `{{provenance_archive}}` | `provenance/`: {{provenance_contents}} |
| `datasheet.md` | Composition, collection, preprocessing, uses and limitations |
| `CHANGELOG.md` | Changes since v{{previous_version}} |
| `croissant.json` | Croissant 1.0 metadata for machine-learning loaders |
| `LICENSE.md`, `SHA256SUMS` | Licence; checksums (`sha256sum -c SHA256SUMS`) |

## Quick start

```python
import pandas as pd

df = pd.read_parquet("trizod_dataset.parquet")
TIERS = ["unfiltered", "tolerant", "moderate", "strict"]  # nested, loose to strict

def training_set(df, tier="tolerant"):
    keep = TIERS[TIERS.index(tier):]  # this tier and every stricter one
    return df[(df.split == "train") & df.train_tier.isin(keep)]

train = training_set(df)               # tolerant, the default
test = df[df.split == "test_trizod"]   # the TriZOD test set
row = train.iloc[0]
seq, g, mask = row["sequence"], row["gscores"], row["mask"]  # g is NaN where mask is False

with open("test.fasta", "w") as fh:    # FASTA input for a predictor
    fh.writelines(f">{i}\n{s}\n" for i, s in zip(test.id, test.sequence))
```

Most uses need a dozen columns: `id`, `sequence`, `gscores`, `mask`, `k`,
`split`, `train_tier`, `test_component`, the conditions `ph`, `temperature` and
`ionic_strength`, and `uniprot_ids`. `columns.md` groups the rest by topic.

Chains of identical sequence share `sequence_group`, so their per-residue lists
align position by position:
`df[df.sequence_group_size > 1].groupby("sequence_group")` overlays replicate
measurements. Other constructs of the same protein share `uniprot_ids` instead
and need a residue alignment.

## Labels

- Train on the continuous G-score (`gscores`) as a regression target, masked by
  `mask`. A residue can have shifts (`k > 0`) and still no score.
- The cuts are for evaluation and are stored as table metadata, not as label
  columns: ordered G < {{cut_ordered}}, disordered G ≥ {{cut_disordered}},
  confidently disordered G ≥ {{cut_confident}}. Each is where the posterior of
  disorder reaches 0.10, 0.50 or 0.90 on {{calibration_set}}, where
  π = {{calibration_pi}}.
- `k` counts the backbone shifts behind a score. {{share_k_lt_10}} of the scored
  residues have k < 10, and their labels are less reproducible. Weight or filter
  by `k` yourself.

## Tiers and splits

{{tier_table}}

- Tiers nest: a strict chain is also moderate, tolerant and unfiltered. A
  tier's training set holds one representative per 50 %/80 % sequence cluster
  (`split == "train"`, `train_tier`).
- **The {{test_set_name}}** (`test_trizod`, n = {{n_test}}) is a fixed list of
  strict chains, the same since v{{test_set_since}}. **CheZOD117**
  (`test_chezod117`, n = {{n_chezod117}}) is the external benchmark.
- No alignment that mmseqs2 reports between a training chain and a test chain
  meets {{leakage_rule}}. This controls homology at that rule; weaker homology
  remains (`datasheet.md`, `known_issues.tsv`).

## Evaluation

- Report residue-level and per-chain Spearman correlation, and the AUC at
  G ≥ {{cut_disordered}}.
- For confidence intervals, resample the {{n_test_components}} homology
  components under the leakage rule (column `test_component`), not chains or
  residues.
- Report also on the test chains without a remote homologue in training
  (`known_issues.tsv`, issue `remote_homolog_profile`), and, for predictors
  trained on CheZOD data, on the test chains whose `chezod1325_overlap` or
  `chezod1174_overlap` is false.
- Earlier TriZOD test sets (Trizod348, v0.2.0, v0.3.0) are partly training data
  here, so results on them do not compare. Results on the TriZOD test set
  compare across versions until a CHANGELOG states a change to it (none since
  v{{test_set_since}}). `provenance/crosswalk/` places every earlier test set in
  this release.

## Formats for one predictor

The deposit holds TriZOD's own tables. Training files in the format of a single
predictor are made from the Parquet: `trizod dataset export-jsonl` writes
UdonPred's JSONL.

## Provenance

BMRB snapshot `{{snapshot_name}}` ({{snapshot_n_entries}} entries, retrieved
{{snapshot_retrieved}}). Scored by TriZOD `{{scoring_commit}}`, Parquet built by
`{{code_commit}}`; `provenance/MANIFEST.json` names the commit that assembled
the deposit. Report errors at {{repository}}/issues.
