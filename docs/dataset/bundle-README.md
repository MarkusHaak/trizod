# TriZOD v{{version}}

<!-- Template: `trizod dataset finalize` renders it into the deposit's README.md
with this build's counts. Fill every count from a placeholder; type none. Keep it
to one screen: details belong in columns.md, datasheet.md and the paper. -->

Per-residue protein disorder labels from BMRB NMR chemical shifts:
{{n_rows}} chains, each with a G-score per residue (0 ordered, 1 disordered),
its sample conditions, four nested quality tiers and a split.
Data {{data_license}}, code {{code_license}} ({{repository}}). Cite this
record's DOI. {{bmrb_acknowledgement}}

| File | Content |
|---|---|
| `trizod_dataset.parquet` | The dataset: one row per chain, {{n_columns}} columns (`columns.md`) |
| `trizod_shifts.parquet` | Every assigned shift, raw and re-referenced; joins on `id` |
| `known_issues.tsv` | Chains with a known issue |
| `{{provenance_archive}}` | Build record, for audits and reproduction |
| `datasheet.md`, `CHANGELOG.md` | Datasheet; changes since v{{previous_version}} |
| `croissant.json`, `LICENSE.md`, `SHA256SUMS` | Metadata for ML tools, licence, checksums |

```python
import pandas as pd
df = pd.read_parquet("trizod_dataset.parquet")
TIERS = ["unfiltered", "tolerant", "moderate", "strict"]       # nested, loose to strict
train = df[(df.split == "train") & df.train_tier.isin(TIERS[1:])]  # tolerant
test = df[df.split == "test_trizod"]                            # {{test_set_short_name}}
g, mask = train.gscores.iloc[0], train["mask"].iloc[0]          # g is NaN where mask is False
```

- **Label:** `gscores`, continuous; train where `mask` is true. Evaluation cuts:
  ordered G < {{cut_ordered}}, disordered G ≥ {{cut_disordered}}, confidently
  disordered G ≥ {{cut_confident}}. `k` counts the shifts behind a score; labels
  with k < 10 are less reproducible.
- **Test sets:** the {{test_set_name}} ({{test_set_short_name}}) and CheZOD117,
  the rows of split `test_trizod` (n = {{n_test}}) and `test_chezod117`
  (n = {{n_chezod117}}).
  Training is separated from both at {{leakage_rule_short}}, as searched by mmseqs2.
- **Evaluation:** Spearman per residue and per chain, AUC at G ≥ {{cut_disordered}};
  for confidence intervals resample `test_component`, not chains. Earlier TriZOD
  test sets (Trizod348, v0.2.0, v0.3.0) overlap this training data.

Snapshot `{{snapshot_name}}`; scored by `{{scoring_commit}}`, split by
`{{chain_commit}}` (the dataset chain), built by `{{code_commit}}`. Issues:
{{repository}}/issues
