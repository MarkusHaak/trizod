# TriZOD dataset construction

This page explains how the TriZOD dataset release is built from BMRB entries
and which rules decide what goes into it. It describes dataset release
**v0.4.3**: the per-tier training sets, the **TriZOD test set** and CheZOD117.
The data are licensed **CC BY 4.0** and the code **MIT**; the BMRB is
acknowledged as the source, and no BMRB licence is claimed.

This page states no counts. Each step writes its counts into a summary file in
its output folder, and `trizod dataset finalize` renders the counts of a release
into the deposit's README, datasheet, CHANGELOG and MANIFEST (templates:
[`bundle-README.md`](bundle-README.md), [`datasheet.md`](datasheet.md),
[`CHANGELOG.md`](CHANGELOG.md)).

## The steps at a glance

`scripts/build_dataset.sh` runs every step from one commit
([Building a release](#building-a-release)). Output paths are relative to the
work dir (`--work-dir`, default `data/interim/build`).

| Step | Command | What it does | Output |
|---|---|---|---|
| 1 | `trizod --filter-defaults <tier> ...` | scores the snapshot once per tier | `data/interim/scored/<tier>/scores.json` |
| 2 | `trizod dataset build` | drops withdrawn, short, bound, placeholder and excluded chains; deduplicates exact sequences | `final_dataset/` |
| 3 | `trizod dataset test-set` | resolves and checks the pinned TriZOD test set | `testset/` |
| 4 | `trizod dataset redundancy` | removes training chains that meet the leakage criterion; clusters the rest | `mmseqs/` |
| 5 | `trizod dataset representatives` | makes the best-quality member each cluster's representative | `mmseqs/train_<tier>_best.fasta` |
| 6 | `trizod dataset package` | stages the bundle and runs the leakage gate | `release_bundle/trizod-dataset-<version>/` |
| 7 | `scripts/build_parquet_dataset.py` | builds the two release tables | `trizod_dataset.parquet`, `trizod_shifts.parquet` |
| 8 | `trizod dataset finalize` | assembles the files to upload | the deposit folder |

Each `trizod dataset` subcommand passes every argument, `--help` included, to
its module.

## Inputs

| Input | Path | Used for |
|---|---|---|
| BMRB snapshot | `data/raw/bmrb_entries_<date>/` (NMR-STAR v3 files, `BMRB_SNAPSHOT.json`) | the source entries |
| CheZOD117 | `data/external/chezod117/CheZOD117_test_set.fasta` (115 chains; 2 of the 117 proteins map to no BMRB chain) | external test set |
| CheZOD117 originals | `data/external/chezod/seth_github/CheZOD117_test_set_sequences.fasta` (the 117 sequences SETH published) | leakage target |
| CheZOD1325 | `data/external/chezod/protein_nmr_1325/allseqs1325.txt` | test-set draw; overlap flag |
| CheZOD1174 | `data/external/chezod/seth_github/CheZOD1174_training_set_sequences.fasta` (SETH's training set) | overlap flag |
| Cross-reference sources | `data/external/xref_sources/<date>/` (`scripts/fetch_xref_sources.py`) | PDB and SIFTS links |
| UniProt sequences | `data/external/uniprot/<date>/` (`scripts/fetch_uniprot_sequences.py`) | UniProt mapping |
| Calibration labels | `XRAY_LABELS`, `HETNOE_LABELS` in `trizod/dataset/release_info.py` | calibration of the G-score cuts |

The dated sources are fetched once per release and carry a SHA-256
`MANIFEST.json`; the build itself downloads nothing.

## 1. Scoring the four tiers

TriZOD scores the snapshot once per filter tier. The tiers are nested:
`strict ⊂ moderate ⊂ tolerant ⊂ unfiltered`. Each run applies the tier's
filters ([`docs/filtering.md`](../filtering.md)), re-references the shifts
(LACS, then the POTENCI-based offset correction; `--rereference-mode both`) and
computes the per-residue Z-score and G-score
([`docs/pipeline.md`](../pipeline.md)). Each record is one chain,
`ID = entryID_stID_entityAssemID_entityID`.

Moderate and strict exclude membrane-mimetic samples: the class rule is in
`trizod/bmrb/membrane.py`, and the cases it cannot see were reviewed by hand
into `trizod/dataset/data/membrane_overrides.tsv`.
`python -m trizod.dataset.scored write` then stamps the scores with the
scoring code, parser and snapshot (`SCORED_BY.json`); the release names its
scoring commit from this stamp.

## 2. Cleaning and deduplication: `trizod dataset build`

`build` reads the four `scores.json` files and the parsed entries
(`tmp/bmrb_entries/*.pkl`) and drops chains in this order
(`final_dataset_summary.json` counts what each screen adds):

| Screen | Drops | Defined in |
|---|---|---|
| withdrawn entries | entries the BMRB no longer lists publicly | `trizod/dataset/data/withdrawn_entries.tsv` |
| length | sequences shorter than 20 residues | `MIN_SEQ_LEN` in `build.py` |
| bound complexes | chains of entries that hold more than one molecule (below) | `trizod/dataset/composition.py`, `trizod/dataset/data/bound_overrides.tsv` |
| placeholders | sequences of which more than 20 % is the literal `X` | `--max-unknown-fraction` (default 0.2) |
| exclusion table | chains whose deposited shifts are known to be wrong | `trizod/dataset/data/excluded_chains.tsv` |

The screens run before deduplication, so another chain with the identical
sequence can still represent it. Dropped chains enter no training pool; the
release table still lists them (`split` = `excluded`, unless they are test
chains).

**Bound complexes.** An entry is bound (`is_bound`) when it has a non-polymer
entity (a ligand, a drug, a metal ion or cofactor), a nucleic-acid entity (DNA,
RNA or a DNA/RNA hybrid), or an assembly with more than one distinct entity.
A `water` entity does not count, nor does a terminal cap deposited as an
entity of its own (the N-terminal acetyl ACE or the C-terminal amide NH2): it is
part of the chain. Homo-oligomers reference one entity several
times and are kept (`--exclude-homo-oligomers` drops them; off by default).
Metal and ligand identities are labels only. An entry that names its partner
only outside its entity records (as a sample component, in the assembly's ligand
count or a row without an entity, or in the entry title) is set bound after
review of its raw file: `trizod/dataset/data/bound_overrides.tsv`, one row per
entry with the evidence. The Parquet's `is_bound` carries the reviewed value,
and each released chain of a listed entry gets the known issue
`is_bound_set_by_review`. A listed entry that holds a pinned TriZOD test chain
(by ID, or by sequence at strict, where the pin is resolved) or a CheZOD117
chain stops the build. Unbound entries whose assemblies still declare a partner
outside their entity records are listed in `final_dataset/declared_partners.tsv`
for review (known issue `is_bound_partner_not_listed`).

**Exclusion table.** Each listed chain gets the known issue `excluded_<reason>`.
A listed chain that is in the pinned TriZOD test set (by ID or sequence) or is
a CheZOD117 chain (by ID) stops the build: the test sets change only
deliberately.

**Exact-sequence deduplication.** Within each tier, chains with an identical
sequence keep one representative, the chain with the highest

```
quality_score = tier_rank × 10⁶ + n_bb_pos × n_bb_types − max |POTENCI offset| (σ)
```

`tier_rank` runs from 1 (unfiltered) to 4 (strict), so a stricter tier always
wins; next come more backbone shifts (positions × atom types), then the
smaller largest POTENCI offset; the chain ID breaks remaining ties. Each
sequence keeps one name across tiers (`global_repr_ID`), which `clusterupdate`
in step 4 needs.

Output: `final_dataset/<tier>/<tier>.fasta` (one record per sequence),
`<tier>_all_ranked.tsv` (every kept chain with its quality score) and
`<tier>_summary.json`; and in `final_dataset/` the `_composition_cache.csv`,
`declared_partners.tsv` and `final_dataset_summary.json`.

## 3. The TriZOD test set: `trizod dataset test-set`

The TriZOD test set is a fixed list of 397 chains, pinned in
`trizod/dataset/pinned/TriZOD_test_set.fasta` with its record in
`TriZOD_test_set.provenance.json`. It has no version of its own: the dataset
version identifies it, and `TEST_SET_SINCE` (0.4.3) names the version since
which the list is unchanged. Releases v0.4.0 to v0.4.2 used 400 chains; v0.4.3
dropped `16887_1_1_1`, `30185_1_1_1` and `50862_1_1_1`, which now exceed the
strict tier's 2.0 σ offset limit. The provenance file records every change to
the list since it was drawn.

The step matches each pinned sequence against the current strict pool
(`--resolve-tier`, default `strict`). When the pinned entry no longer
represents its sequence, the chain that now does replaces it. It writes
`testset/TriZOD_test_set.fasta`, `TriZOD_test_set_labels.tsv` (`test_id`,
`pinned_id`, `substituted`, `label_tier`, `length`) and
`build_test_set_summary.json`.

Before it writes anything, the step checks three gates and reports every
problem at once:

| Gate | Fails when |
|---|---|
| resolution | a pinned sequence is no longer in the strict pool (a rule change, a rescore, a withdrawn entry) |
| CheZOD117 overlap | a pinned chain meets the [leakage criterion](#the-leakage-criterion) against a CheZOD117 chain or original sequence |
| within-test duplicate | two pinned chains share ≥ 50 % identity over ≥ 80 % of either chain (same search and bit floor) |

A failed gate stops the build: the list never shrinks silently. A change to it
is deliberate: a new pin with its provenance, `TEST_SET_SINCE` set to the new
dataset version, and a CHANGELOG entry.

The test set is disjoint from CheZOD117 at the leakage criterion, but not from
every CheZOD set: some test chains overlap CheZOD1325 or CheZOD1174
([CheZOD overlap flags](#chezod-overlap-flags)).

**How the list was drawn.** `--redraw --confirm-redraw` reruns the seeded
recipe and overwrites the pin:

1. Cluster the strict unique sequences with CheZOD117 and CheZOD1325 at 30 %
   identity / 80 % coverage.
2. Drop every cluster that contains a CheZOD sequence.
3. Sample 25 % of the remaining clusters at random (seed 42).
4. Recluster their members at 50 % / 80 %; the representatives are the test
   set.

The draw is not stable when the pool changes, even with the same seed, so a
redraw breaks comparison with every earlier release.

## 4. Leakage removal and clustering: `trizod dataset redundancy`

### Leakage targets

The training sets are separated from two held-out sets, and only these: the
TriZOD test set and CheZOD117. CheZOD117 is searched as its 115 released
chains and as the 117 original sequences, because none of the originals is
identical to its released chain and two ("hmbdi" and "6078") match none at all.
CheZOD1325 enters only the test-set draw; it is not a leakage target.

### The leakage criterion

A training chain leaks into a test chain when one alignment between them
reaches **≥ 30 % identity and ≥ 27 bits over ≥ 80 %** of the chain the rule
names (`--leakage-rule`, defined in `trizod/dataset/mmseqs.py`):

| Rule | ≥ 80 % of | Also catches |
|---|---|---|
| `either` (default; used for releases) | the test chain or the training chain | everything `test` catches, plus a training chain contained in a longer test chain |
| `test` | the test chain | a longer construct that contains a test protein; a shorter chain whose gapped alignment spans the test chain |

- Both search directions count: training chains as queries, and test chains as
  queries. The score is symmetric, but the aligned span is not always.
- Every reported alignment counts, the best one and up to 10 alternatives
  (`--alt-ali 10`), so a repeat or tandem construct is caught on its second
  alignment too.
- Coverage is the aligned span, `(end − start + 1) / length`, gaps included.
- The training chain of a hit is removed, never the test chain.

**Why a bit score.** An alignment must be significant, or chance alignments of
short chains would count. An E-value depends on the query length and the size
of the target database, so one pair could pass in one direction and fail in
the other; a bit score belongs to the alignment alone, so every search and the
release gate agree. 27 bits is the lowest score the earlier cut of E ≤ 10⁻³
admitted against the test-set database, so the floor removes every pair that
cut removed. For two 100-residue chains, a chance alignment of 27 bits has a
pairwise E-value of about 10⁻⁴.

**How mmseqs runs it.** `mmseqs easy-search` with `--min-seq-id 0 -c 0
--cov-mode 1 --prefilter-mode 2 -e 100 --alt-ali 10 --dbtype 1`. mmseqs gets no
identity or coverage threshold, because it would skip pairs by length ratio
(`-c`) or drop the alternative alignments behind a weak best one
(`--min-seq-id`). `--prefilter-mode 2` aligns every pair. `-e 100` only lets
mmseqs report every alignment above the floor; `check_evalue_headroom` fails a
search in which that cap could have hidden one. `is_leak` applies the
thresholds to every parsed alignment. The same search serves stage 2, the
package gate, the test-set gates, the CheZOD overlap flags and
`test_component`.

### Stage 1: remove cluster members

Cluster the unfiltered superset with the test sequences (`easy-cluster
--min-seq-id 0.3 -c 0.8`, coverage of both chains) and drop every training
chain that shares a cluster with a test chain. This catches chains joined to a
test chain through a third chain, but it is no exhaustive closure (mmseqs'
clustering defaults: E ≤ 10⁻³, at most 20 prefilter hits per query). Coverage
of both chains is on purpose: one-sided coverage would let a long multi-domain
construct pull unrelated fragments into one cluster. Stage 2 handles
containment.

### Stage 2: search and remove

Search the training chains against the test sets with the leakage search and
drop every training chain that meets the criterion. The search runs once, on
the unfiltered superset; each tier keeps the hits of its own chains (the tiers
nest, and a bit score does not depend on database size). Hits:
`mmseqs/<tier>_testset_hits.tsv` and `<tier>_testset_hits_reverse.tsv`;
remaining chains: `<tier>_no_testset.fasta`. The rule is recorded in
`mmseqs/leakage_rule.json` for the package gate.

### Clustering

Cluster the strict remainder at **50 % identity / 80 % coverage**
(`mmseqs cluster`), then add moderate, tolerant and unfiltered in that order
with `mmseqs clusterupdate`, so each tier extends the clusters of the next
stricter one. Both keep mmseqs' clustering defaults (`clusterupdate` allows 300
prefilter hits when it searches the new sequences against the old
representatives). Output: `train_<tier>_clu.tsv`, `train_<tier>.fasta`.

Every clustering and the test-set draw use `--alignment-mode 3 --cov-mode 0
-s 7.5 --comp-bias-corr 0 --mask 0` (`COMMON`). In a clustering, mmseqs 18 sets
`--comp-bias-corr 1` itself for the cascade steps after the first, so the 0
holds for the first step only. Releases use MMseqs2 18-8cc5c;
`build_dataset.sh` refuses any other MMseqs2 build unless `--any-mmseqs` is
given (dry runs only).

## 5. Quality-best representatives: `trizod dataset representatives`

mmseqs picks representatives without regard to data quality. This step makes
the member with the highest `quality_score` each cluster's representative
(ties broken by ID) and writes `train_<tier>_best.fasta`, the canonical
training set of the tier. The clusters do not change;
`cluster_repr_overrides_<tier>.tsv` lists those whose representative moved.

## 6. Package and leakage gate: `trizod dataset package`

`trizod dataset package --version <version>` stages the bundle the release
tables are built from, in `release_bundle/trizod-dataset-<version>/`:
`train/<tier>/` (the training FASTAs and `clusters*.tsv`), `scores/<tier>/`
(the labels), `test/` (the CheZOD117 FASTA, its original sequences and the
TriZOD test FASTA and labels) and `MANIFEST.json` (checksums, counts, the
scoring stamp, the leakage rule). `--include-str` adds the re-referenced
NMR-STAR files.

Its **leakage gate** checks every training and redundant row of every tier
(the training FASTAs and every member of every `clusters*.tsv`) against every
test FASTA, CheZOD117 originals included. It fails, listing every offending
pair, if a training row:

- shares an ID or an exact sequence with a test chain;
- is an exact substring of a test chain, or contains one, over ≥ 20 residues
  (under either rule); or
- meets the leakage criterion under the rule in `mmseqs/leakage_rule.json`.

The gate runs mmseqs, which must be on `PATH`. `--leakage-rule` may only
restate the recorded rule. Under rule `test`, a training chain contained in a
longer test chain stays in training, so the substring check fails such a build
when that chain has ≥ 20 residues.

## 7. The release tables: `scripts/build_parquet_dataset.py`

The script builds two tables from the bundle. `trizod_dataset.parquet` has one
row per scored chain, sorted by `(entry_id, id)` in row groups of 500.
`trizod_shifts.parquet` holds every assigned shift on a canonical residue,
backbone and side chain, as deposited and, where one transfers, re-referenced;
each C, CA, CB and N shift is flagged in scaled-MAD units against the frozen
reference `trizod/shifts/mad_reference.csv`.

`split` places each chain: `train` (a training representative; `train_tier`
names the strictest tier), `redundant` (in a training pool, not a
representative), `test_trizod`, `test_chezod117`, or `excluded` (in no training
pool: dropped in step 2 or 4, or a duplicate of a sequence another chain
represents; `sequence_group` links identical sequences). Tier T trains on the
rows with `split == "train"` and `train_tier` T or stricter.
[`columns.md`](columns.md), the column dictionary, is generated from the script
(`--write-column-dictionary`).

The table metadata records the release identity, the code, scoring and
dataset-chain commits, the BMRB snapshot, the test set, and the G-score cuts
with their rule. With `--calibration <framework dir>` it also records the
calibration of the cuts, which the threshold framework
(`scripts/validation/threshold_calibration/framework/compute.py`) fits with
the test splits held out. The cuts are metadata, never label columns.

### UniProt and PDB cross-references

The links come from the snapshot's NMR-STAR files (`--bmrb-dir`,
`trizod/bmrb/xrefs.py`), each with its provenance: `exact` (the PDB entry
deposited with the BMRB entry), `author` (supplied by the depositor), `blast`
(BMRB annotators' BLAST hits, homologues included) or `unspecified`. With
`--xref-sources`, a chain also takes the SIFTS UniProt accession of a chain of
its PDB structure whose SEQRES matches it (≥ 90 % coverage, ≥ 95 % identity;
`trizod/bmrb/xref_sources.py`).

- `pdb_ids`: the PDB IDs of `exact`, `author` and BMRB tracking links. An
  `author` link may name another construct, a complex or a homologue.
- `uniprot_ids` (needs `--uniprot-source`): each candidate accession is aligned
  to the chain (`trizod/bmrb/uniprot_map.py`), tier by tier: the author
  accessions of the chain's own entity, the best SIFTS match, entry-level
  author accessions (only in entries with one polypeptide entity), then other
  links at 100 % identity over the whole chain. The first tier with an
  accession at ≥ 80 % identity over ≥ 50 % of the chain (or ≥ 30 residues)
  wins. A chain left without one is searched against the UniProt file with
  MMseqs2 and keeps hits at ≥ 95 % identity over ≥ 50 %
  (`uniprot_source` = `sequence`).
- `uniprot_identity`, `uniprot_coverage` and `uniprot_positions` (each
  residue's 1-based UniProt position; null for a tag, linker or insertion)
  describe the alignment to `uniprot_ids[0]`. Accessions the file lacks are
  listed in `<out stem>.uniprot_missing.txt`.

### CheZOD overlap flags

`chezod117_overlap`, `chezod1325_overlap` and `chezod1174_overlap` flag every
chain that meets the leakage criterion (rule `either`) against at least one
sequence of that set (`trizod/dataset/chezod_overlap.py`; CheZOD117 includes
the original sequences). Training and redundant rows never overlap CheZOD117.
The other two flags let a benchmark keep only the test chains clean of a
predictor's training data (SETH and ADOPT train on CheZOD1174, ODiNPred on
CheZOD1325).

### Sequence alphabet

A released `sequence` holds the 20 standard residues plus X (unknown or
non-standard), U (selenocysteine) and Z (Glx), so a tokenizer that knows the 20
residues and X needs only U and Z mapped. It is the deposited one-letter code,
or the `_Entity_comp_index` loop where that code disagrees with it or is
absent. A trailing run of non-letters (such as `*`) is stripped with its
position in every per-residue array; an internal non-letter becomes `X`
(`normalize_sequence` in `trizod/bmrb/bmrb.py`).

## 8. The deposit: `trizod dataset finalize`

`finalize` writes exactly the files to upload. Zenodo has no folders, so the
files are flat and the build record is one archive:

| File | Content |
|---|---|
| `trizod_dataset.parquet`, `trizod_shifts.parquet` | the two tables; the test sets are rows of the chain table, and its column `test_component` is the resampling unit |
| `README.md`, `datasheet.md`, `CHANGELOG.md` | rendered from the templates in `docs/dataset/` with the build's counts |
| `columns.md` | the column dictionary |
| `known_issues.tsv` | one row per chain and issue: `chain_id`, `issue`, `evidence` |
| `LICENSE.md`, `croissant.json`, `SHA256SUMS` | the licence; Croissant 1.0 + RAI metadata; checksums of every uploaded file |
| `trizod_provenance_v<version>.zip` | `provenance/`: `MANIFEST.json`, `bmrb_files.sha256`, `class_balance.tsv`, `test_set/` (pin record, CheZOD117 originals), `crosswalk/`, the test-set similarity audits, `known_issues_inputs/` and, with `--validation`, `VALIDATION.json` and `VALIDATION.md` |

`MANIFEST.json` lists every archived file with its checksum and counts, the
version and DOI, the licence, the snapshot and cross-reference-source hashes,
the cuts and calibration, the leakage rule, and three commits: the scoring
commit (from `SCORED_BY.json`), the dataset-chain commit (steps 2 to 6) and the
build/finalize commit.

The deposit describes the release as it is: the CHANGELOG compares it with the
previous published version only, and `known_issues.tsv` lists properties of
the released chains. The known issues are computed
(`trizod/dataset/known_issues.py`) from the release, the bundle, the build's
parsed entries (`--pkl-dir`: pH*/pD readings, temperature and pressure units),
the optional tables (`--construct-caveats`, `--ionic-drivers`), the similarity
audits and `docs/dataset/known_issues_reviewed.tsv`. A missing input is stated
as "not assessed".

`finalize` refuses:

- a Parquet without calibration or without the UniProt mapping
  (`--allow-uncalibrated`, `--allow-unmapped` for dry runs);
- bundle test FASTAs that disagree with the Parquet's test rows, or a scoring
  or dataset-chain commit that differs from the one the deposit would name;
- identical sequences with different `design_class` values (except those in
  `trizod/dataset/data/design_class_exceptions.tsv`);
- a chain of the exclusion table outside split `excluded`;
- a BMRB snapshot whose file count differs from the one the Parquet names;
- a test chain that meets the
  [shared-construct criterion](#the-shared-construct-criterion), or a review
  that no longer matches the release;
- a test × training pair that shares a UniProt accession and meets the leakage
  criterion;
- an absolute path of the build machine in any shipped file.

The same inputs give byte-identical files in any output folder (the archive's
bytes also depend on the zlib build). Views for one predictor are not part of
the deposit: `trizod dataset export-jsonl` writes UdonPred's JSONL and
`trizod dataset deploy` a per-residue G-score FASTA.

## How training is separated from the test sets

The training sets are separated from the TriZOD test set and CheZOD117 at a
stated criterion. No training or redundant row meets the leakage criterion
against a test chain, or shares an exact substring of ≥ 20 residues with one
(stage 2 and the package gate), and the two test sets are disjoint from each
other at the criterion (step 3). A model can therefore train on any
`train_<tier>` set and be evaluated on CheZOD117 (the established benchmark,
comparable to ODiNPred and SETH) and on the TriZOD test set (larger, drawn from
the BMRB's own distribution), with homology controlled at that criterion.

Similarity below the criterion remains, and the deposit counts it:

- shared domains: two constructs of one protein that overlap over less than
  80 % of both chains stay on both sides;
- remote homologues (a 3-iteration MMseqs2 profile search against the tolerant
  training representatives; known issue `remote_homolog_profile`);
- test chains that share a UniProt accession with a training chain
  (`shared_uniprot_accession`) or a construct below the shared-construct
  criterion (`shared_construct_kept`);
- overlap with the corpora protein language models were pretrained on.

Earlier TriZOD test sets are not comparable with this one; the deposit's
crosswalk relates them by exact sequence. For confidence intervals, resample by
`test_component`, the homology components of the test set under the leakage
rule.

### The shared-construct criterion

Expression tags can hide how much of a test chain is a training construct. A
test chain meets the shared-construct criterion when, after the tags of both
chains are removed, an **identical run of ≥ 30 residues** with a training
chain (`split` `train` or `redundant`) **covers ≥ 50 % of the test chain's
scored residues**. The tags removed are His tags, thrombin, TEV and HRV-3C
sites, the RIKEN `GSSGSSG` / `SGPSSG` flanks and a GB1 fusion
(`strip_expression_tags` in `trizod/dataset/shared_constructs.py` has the
patterns).

Such a chain is no valid test chain, so `finalize` refuses the release and the
list must change. Every test × training pair with such a run after tag removal
(an exhaustive scan), plus the pairs found by a tag-stripped homology search,
is reviewed in `trizod/dataset/data/shared_construct_review.tsv`. `finalize`
re-derives every pair from the release, fails on a pair the review lacks, and
ships the review. Regenerate it after a rebuild:

```bash
uv run --with pyarrow python -m trizod.dataset.shared_constructs \
    --parquet <trizod_dataset.parquet> --out trizod/dataset/data/shared_construct_review.tsv
```

## Release identity

`trizod/dataset/release_info.py` holds the values every release file repeats:

| Constant | Value |
|---|---|
| `DATASET_VERSION` | `0.4.3` (`PREVIOUS_VERSION` `0.4.2` is the CHANGELOG's baseline) |
| `CONCEPT_DOI` | `10.5281/zenodo.21309963` (all versions) |
| `TEST_SET_NAME`, `TEST_SET_SINCE` | `TriZOD test set`, `0.4.3` |
| `DATA_LICENSE_NAME`, `CODE_LICENSE` | `CC BY 4.0`, `MIT` |
| `CUTS` | 0.15 / 0.35 / 0.70: ordered below 0.15, disordered at G ≥ 0.35, confidently disordered at G ≥ 0.70 |
| `K_MIN_RELIABLE` | 10: a reliability note on `k`, not a filter |
| `UNIPROT_SOURCE`, `XRAY_LABELS`, `HETNOE_LABELS` | the dated build inputs, relative to the data root |

`CITATION.cff`, `.zenodo.json` and `pyproject.toml` must agree with it;
`tests/test_release_docs.py` and `finalize` check this.

## Building a release

```bash
# MMseqs2 18-8cc5c first on PATH; a clean commit
scripts/build_dataset.sh --bmrb-dir data/raw/bmrb_entries_<date> \
    --xref-sources data/external/xref_sources/<date> --out <build dir> \
    --data-root <checkout holding data/> [--uniprot-source data/external/uniprot/<date>] \
    [--xray-labels <residues.parquet>] [--hetnoe-labels <noe_residues_primary.parquet>] \
    [--construct-caveats <TSV>] [--ionic-drivers <TSV>] [--seed-cache <earlier tmp/>]
```

From one commit, the script scores the four tiers and stamps them; runs
`trizod dataset build`, `test-set`, `redundancy`, `representatives` and
`package` (rule `either`); builds both Parquets without calibration; runs the
threshold framework on that build; rebuilds `trizod_dataset.parquet` with
`--calibration`; and runs `finalize` into `<build dir>/release/`. Nothing is
uploaded.

It reuses scores only when their `SCORED_BY.json` stamp shows this checkout's
scoring code, parser and snapshot and a clean commit; otherwise it stops
(`--rescore` scores again; `--allow-dirty` accepts uncommitted code for dry
runs). The UniProt and label inputs default to the paths in `release_info.py`
under `--data-root`; a missing label file, CheZOD folder or earlier test set
(for the crosswalk) stops the build early. Scoring an 18k-entry snapshot takes
hours.

The last steps by hand:

```bash
uv run --with pyarrow python scripts/build_parquet_dataset.py \
    --in-bundle <bundle> --out <trizod_dataset.parquet> --shifts-out <trizod_shifts.parquet> \
    --composition-csv <work-dir>/final_dataset/_composition_cache.csv \
    --pkl-dir <the build's tmp/bmrb_entries> --root <the build's data root> \
    --bmrb-dir <snapshot> --xref-sources <xref dir> \
    --uniprot-source data/external/uniprot/<date> --calibration <framework dir>
uv run --with pyarrow python -m trizod.dataset.finalize --parquet <trizod_dataset.parquet> \
    --shifts <trizod_shifts.parquet> --bundle <bundle> --bmrb-dir <snapshot> \
    --out <release dir> --crosswalk-root <checkout holding data/> \
    --pkl-dir <the build's tmp/bmrb_entries> \
    [--construct-caveats <TSV> --xref-sources <xref dir>] [--ionic-drivers <TSV>] \
    [--validation <VALIDATION.json>] \
    [--calibration-input <the Parquet the framework calibrated on>]
# refresh an existing shift table's metadata (release keys, counts) without rebuilding it
uv run --with pyarrow python scripts/build_parquet_dataset.py --in-bundle <bundle> \
    --restamp-shifts <trizod_shifts.parquet> --pkl-dir <the build's tmp/bmrb_entries> \
    --bmrb-dir <snapshot>
```

`scripts/build_mad_reference.py` regenerates the far-outlier reference from a
shift table. It is not part of a routine build: the committed reference is
frozen on purpose, so rerun it only to move the flag deliberately, and commit
the result.
