# TriZOD — Project Instructions

TriZOD scores per-residue disorder from BMRB NMR chemical shifts (Z- and G-scores
against POTENCI random-coil predictions) and builds the released, redundancy-reduced
dataset from those scores.

## Quick start
- Package manager: `uv`. Install with `uv sync --group dev`.
- CLI: `uv run trizod --help`
- Tests: `uv run --with pyarrow python -m pytest tests/ -v`. Keep `python -m`: a bare
  `uv run --with pyarrow pytest` once skipped the Parquet tests silently (uv 0.13.8).
- Lint: `uv run ruff check trizod/ tests/ scripts/` and
  `uv run ruff format --check trizod/ tests/ scripts/`

## Before every commit
1. `uv run ruff check trizod/ tests/ scripts/`
2. `uv run ruff format --check trizod/ tests/ scripts/`
3. `uv run --with pyarrow python -m pytest tests/ -v`

All three must pass. Show the staged files and the proposed commit message, then wait
for the user's approval before committing.

## Conventions
- Python >= 3.11; ruff for linting and formatting (rules in `pyproject.toml`).
  Never apply ruff's unsafe fixes: they can change numbers, order or output.
- pytest treats warnings as errors (`filterwarnings = ["error"]`); a new warning fails
  the suite. Fix its cause, or add a commented, temporary ignore.
- Scientific variable names are allowed (`T`, `pH`, `Ion`, `N`, …); see the ruff ignore rules.
- Never claim zero leakage: training is separated from the test sets at a stated
  criterion (see "Dataset build").

## Code map

### Scoring
- `trizod/cli/main.py` — the Typer CLI (`trizod = "trizod.cli.main:app"`).
  - `trizod` itself (no subcommand, the `score` callback) runs the scoring. It keeps
    the argparse flag names and the tier presets.
  - A list option takes one value per flag (repeat the flag); `""` clears a
    keyword, cosolvent or physical-state list.
  - `--no-offset-correction` on its own means `--rereference-mode none`.
  - `trizod dataset …` forwards every argument, `--help` included, to the module's
    own argparse (`DATASET_COMMANDS`).
- `trizod/trizod.py` — orchestration:
  - `run_scoring_pipeline()`, the `filter_defaults` DataFrame and `output_dataset()`;
  - the DataFrame builders `fill_row_data()`, `create_peptide_dataframe()` and
    `compute_scores_row()`, which take the parsed entries as `bmrb_entries` or from
    the frame's `entry` column.

  It re-exports `trizod.pipeline` and `trizod.cache` names for backward
  compatibility; `python -m trizod.trizod` runs the CLI.
- `trizod/pipeline.py` — stateless steps: `find_bmrb_files()`, `load_bmrb_entries()`,
  `prefilter_dataframe()`, `postfilter_dataframe()`, `print_filter_losses()`,
  `compute_scores()`.
- `trizod/potenci/potenci.py` — POTENCI random-coil predictions (public API `get_pred_shifts()`).
- `trizod/scoring/scoring.py` — Z- and G-scores and the POTENCI-based offset correction.
- `trizod/lacs/lacs.py` — LACS re-referencing, a port of BMRB's MATLAB program (`ord.m`
  for 13C/HA, `ordN.m` for N/HN); `docs/lacs.md` lists the differences.
- `trizod/cache.py` — the POTENCI prediction cache (see "Caching").
- `trizod/constants.py` — shared constants (`BACKBONE_ATOMS`, `REFINED_WEIGHTS`, amino-acid maps).
- `trizod/provenance.py` — code versions for the cache keys, and the git revision.

### Parsing and cross-references
- `trizod/bmrb/bmrb.py` — NMR-STAR parsing (`Entity`, `Assembly`, `SampleConditions`,
  `ShiftTable`, `BmrbEntry`).
- `trizod/bmrb/membrane.py` — membrane-mimetic classes (regex → class, CMC, MW) and the
  per-sample rule behind `membrane_mimetic_sample`.
- `trizod/bmrb/xrefs.py` — per-chain UniProt and PDB cross-references with their
  provenance (`exact`, `author`, `sifts`, `unspecified`, `blast`), read from the
  NMR-STAR files. It is kept out of `bmrb.py`, so it does not change
  `bmrb_parser_version()` (a cache key).
- `trizod/bmrb/xref_sources.py` — the dated external sources (BMRB–PDB match list,
  wwPDB SEQRES, SIFTS), checked against their `MANIFEST.json`.
  - A chain takes a SIFTS accession from a PDB chain whose SEQRES matches it (aligned
    with `trizod.align`, ends not trimmed), at coverage >= 90 % and identity >= 95 %.
  - An X in the chain counts as matched on its parent residue, as long as such X are
    no more than the identical pairs.
  - `chain_links()` and `ExternalSources.load_for()` give a chain's ranked links.
- `trizod/bmrb/uniprot_source.py` — the dated UniProt sequence file, checked against its
  `MANIFEST.json`. It holds Swiss-Prot, every UniProtKB entry linked to a PDB or BMRB
  entry, and the snapshot's own accessions; inactive accessions are kept with their
  successors.
- `trizod/bmrb/uniprot_map.py` — aligns a chain to each candidate accession (ends trimmed).
  - It keeps a linked accession at >= 80 % identity over >= 50 % of the chain or
    >= 30 residues, and a search hit at >= 95 % over >= 50 %.
  - `choose()` walks the evidence tiers, then the search, and returns the kept
    accessions plus each residue's 1-based UniProt position (null for tags and
    insertions).
  - `choose_chain()` adds the kept source, for the build and the X-ray labels.
- `trizod/align.py` — the one pairwise aligner of the code base.
  - `local_align()` is a numpy Smith-Waterman: BLOSUM62 with X = 0, gap open 11 and
    extend 1. It breaks ties as Biopython's `PairwiseAligner` does and has an
    exact-substring shortcut.
  - `trim_ends()` drops mismatch-dominated ends.
  - It is not part of the hashed scoring sources.
- `trizod/shifts/` — the released chemical-shift table: extraction per chain
  (`extract.entry_chains`), re-referencing (`correct.py`), far-outlier flags
  (`outliers.py`) and the Parquet writer.
- `trizod/io/` — `fasta.py` (FASTA read/write) and `str_writer.py` (re-referenced
  NMR-STAR output, `write_rereferenced_str()`).
- `trizod/figures/chezod.py` — CheZOD1325 loaders and the per-entry comparison, used by
  `scripts/figures/paper` and `scripts/validation`. `best()` takes the record with the
  most identical residues in the local alignment.
- `trizod/figures/build_entries.py` — a build's parsed entries from its pickle cache,
  for Supp. Fig. S3. Pickles of other parsing code are re-parsed in memory from the raw
  snapshot, once the file matches the hash its pickle recorded.
- `trizod/paths.py`, `trizod/offsets.py` — repository paths, and the offset column
  names and units.

## Scoring pipeline
`run_scoring_pipeline()` in `trizod/trizod.py` runs these steps:
1. Parse the arguments: the tier preset (`--filter-defaults`) first, then per-filter overrides.
2. Find and load the BMRB files (`find_bmrb_files()`, `load_bmrb_entries()`), with a
   pickle cache in `tmp/bmrb_entries/`.
3. Prefilter the entries with the criteria of `filter_defaults` (`prefilter_dataframe()`).
4. Score each entry (`compute_scores_row()` → `compute_scores()`).
5. Post-filter (`postfilter_dataframe()`): entries over `max-offset` are excluded or masked.
6. Write JSON (and optionally CSV) with `output_dataset()`, and report the losses per
   filter (`print_filter_losses()`: filtered and uniquely filtered).

## Caching
`--cache-dir` defaults to `./tmp`. Every cache key includes the version of the code
that wrote it, so a code, parser or input change misses the cache.
- `tmp/bmrb_entries/` — pickled `BmrbEntry` objects.
  - Each is stamped with `bmrb_parser_version()`, a hash of `bmrb.py` and
    `constants.py` (whose `AA3TO1` builds `Entity.seq`), and with the SHA-256 of its
    `.str` file.
  - A stale pickle is re-parsed and overwritten.
- `tmp/potenci/` — POTENCI predictions as JSON, keyed by sequence, T, pH, ionic
  strength, the pH-correction flag and `potenci_cache_version()`.
  - It does not depend on the filters, so re-runs with other filter settings mostly
    hit the cache.
- `tmp/wSCS/` — scored weighted shifts as `.npz`.
  - The key is the entry and shift-table IDs, the re-reference mode,
    `scoring_cache_version()` (LACS, scoring, POTENCI code and tables, constants),
    `bmrb_parser_version()` and a digest of the inputs (file hash, sequence, T, pH,
    ionic strength).

## Filtering
- Four stringency tiers: `unfiltered`, `tolerant`, `moderate`, `strict`. The defaults
  per tier are the `filter_defaults` DataFrame in `trizod/trizod.py`; every filter can
  be overridden on the CLI. `docs/filtering.md` is the full reference.
- Condition rules:
  - `max-pressure-bar`: 400 bar from tolerant up; an unrecorded pressure is ambient.
  - `exclude-membrane-mimetic`: moderate and strict. The class rule is in
    `trizod/bmrb/membrane.py`, the verdict in `membrane_mimetic_sample`, and reviewed
    entries in `trizod/dataset/data/membrane_overrides.tsv`.
  - `ionic-strength-range`: [0, 0.5] M in strict.
  - The 273 K placeholder: `SampleConditions.get_temperature()` reads exactly
    "273"/"273.0" K as not deposited unless the entry text states 0 °C, and flags it
    `temperature_placeholder`.
  - Imputed conditions: with `default-conditions` (every tier but strict) a missing
    pH, temperature or ionic strength is 7.0, 298 K or 0.1 M. `fill_row_data()`
    marks each in `pH_imputed`, `temperature_imputed` or `ionic_strength_imputed`
    (Parquet `ph_imputed`, …), by reading the condition again without the default.

## Re-referencing and offset correction
Two complementary corrections of systematic referencing errors, both part of scoring:
1. **LACS** (`trizod/lacs/`) corrects the raw observed shifts, for structured and
   disordered residues alike.
   - It uses the random-coil table of `ord.m`, with its pH >= 4 values at every pH.
   - `scoring.apply_lacs_correction()` is called from `get_offset_corrected_shifts()`.
     It runs for `--rereference-mode both` (the default) and `lacs`, and is skipped
     for `potenci-only` and `none`.
   - Offsets are applied as fitted for C, CA, CB, HA, N and HN; never for HB.
2. **POTENCI-based correction** (`scoring.py`) runs after LACS. It removes residual
   bias against the POTENCI predictions: an AIC-chosen global offset plus a 9-residue
   rolling window.

`REFINED_WEIGHTS` in `constants.py` are the constants of the CheZOD program (Nielsen &
Mulder); how they were derived is not documented.

## Dataset build (`trizod dataset …`)
The modules are in `trizod/dataset/`; `scripts/build_dataset.sh` runs the whole chain.

### Subcommands
- `build` (`build.py`) — removes bound complexes, deduplicates exact sequences and
  ranks by quality → `final_dataset/`.
- `test-set` (`testset.py`) — resolves the pinned TriZOD test set and gates it → `testset/`.
- `redundancy` (`redundancy.py`) — two-stage removal of test-set leakage, then MMseqs2
  clustering → `mmseqs/`.
- `representatives` (`representatives.py`) — replaces each MMseqs2 cluster
  representative with the quality-best member.
- `package` (`package_release.py`) — stages the bundle the Parquet is built from, with
  its MANIFEST and the leakage gate.
- `deploy` (`deploy_fasta.py`) — the UdonPred FASTA with per-residue G-score labels.
- `export-jsonl` (`export_jsonl.py`) — the UdonPred v2 view of the release Parquet:
  `trizod_<tier>/{train,valid,test}.jsonl` (`id`, `x_0`, `y`; 999 = masked) with a
  cluster-seeded valid split, checked back against the Parquet.
- `test-crosswalk` (`testset_crosswalk.py`) — every earlier TriZOD test set (Trizod348,
  v0.2.0, the pins, v0.3.0) against the release, by exact sequence.
- `finalize` (`finalize.py`) — assembles exactly the 11 files to upload (Zenodo has no
  folders). It is deterministic.
  - The files:
    - the two Parquets: the test sets are rows, and the resampling unit is the column
      `test_component`;
    - README, datasheet and CHANGELOG, rendered from the `docs/dataset/` templates
      (keep them short);
    - `columns.md`, `known_issues.tsv`, LICENSE, `croissant.json` and `SHA256SUMS`;
    - `trizod_provenance_v<version>.zip`: the MANIFEST, BMRB file hashes, class
      balance, the test-set record with the CheZOD117 originals, the crosswalk,
      similarity audits and the known-issue inputs.
  - The predictor views (JSONL, deploy FASTA) are not shipped.
  - It refuses an uncalibrated Parquet or one built without `--uniprot-source`;
    `--allow-uncalibrated` and `--allow-unmapped` exist for dry runs.

### Rules that decide the data
- **Leakage criterion** (`mmseqs.py`): >= 30 % identity over >= 80 % of either chain,
  >= 27 bits, searched in both directions.
- **Leakage targets:** the TriZOD test set and CheZOD117 (the released chains plus the
  117 original SETH sequences in `data/external/chezod/seth_github/`), nothing else.
- **TriZOD test set:** a fixed list of 397 chains, resolved against the strict pool
  (`testset.py`, `RESOLVE_TIER`) from `trizod/dataset/pinned/TriZOD_test_set.fasta`.
  - It has no version of its own: the dataset version identifies it, and
    `release_info.TEST_SET_SINCE` is the version since which it is unchanged.
  - `test-set` stops with an error, never a quiet removal, when a pinned chain:
    - leaves strict;
    - meets the leakage criterion against CheZOD117;
    - nearly duplicates another test chain.
  - Changing the list is deliberate: a new pin with its provenance, `TEST_SET_SINCE`
    and the CHANGELOG.
  - A test chain that meets the shared-construct criterion (`shared_constructs.py`)
    stops `finalize`.
- **Curated exclusions:** `trizod/dataset/data/excluded_chains.tsv`, read by
  `excluded.py`, lists chains with known wrong deposited shifts.
  - `build` puts them in split `excluded` with the reason.
  - Listing a pinned test chain or a CheZOD117 chain there is an error.
- **Reviewed `is_bound`:** `trizod/dataset/data/bound_overrides.tsv`, read by
  `bound_overrides.py`, sets `is_bound` of entries that name their partner only
  outside their entity records (sample components, assembly ligand counts, title).
  - `build` applies it to the composition table, so the Parquet's `is_bound`
    carries it; `finalize` lists each released chain as `is_bound_set_by_review`.
  - An entry holding a pinned test chain (by ID, or by sequence at strict) or a
    CheZOD117 chain stops `build`.
  - `composition.py` counts the terminal caps ACE and NH2, when deposited as an
    entity of their own, as part of the chain: never as a partner.
- **Designed proteins:** `designed.py` reads the curated list
  `data/designed_entities.tsv`, and `data/design_class_exceptions.tsv` for chains left
  without a class on purpose. Together they give the Parquet's `design_class`.

### Release identity and metadata
- `release_info.py` holds:
  - the dataset version (`DATASET_VERSION`) and the test-set name ("TriZOD test set");
  - the licences: data CC BY 4.0, code MIT;
  - the G cuts 0.15 / 0.35 / 0.70 (G >= t; metadata only, never label columns) and
    the k >= 10 note;
  - the dated build inputs relative to the data root (`UNIPROT_SOURCE`, `XRAY_LABELS`,
    `HETNOE_LABELS`).

  `CITATION.cff`, `.zenodo.json` and `pyproject.toml` must agree with it
  (`tests/test_release_docs.py`).
- `scripts/build_parquet_dataset.py` writes the Parquet metadata (`table_metadata()`,
  `COLUMN_DOCS`, `--calibration <framework dir>`) and the column dictionary
  (`--write-column-dictionary docs/dataset/columns.md`).
- **UniProt mapping:** `--uniprot-source data/external/uniprot/<date>` (default
  `release_info.UNIPROT_SOURCE`).
  - It aligns every chain's candidate accessions (`xrefs.uniprot_tiers`), searches the
    chains left without one with MMseqs2 (`uniprot_source` = `sequence`), and fills
    `uniprot_identity`, `uniprot_coverage` and `uniprot_positions`.
  - Accessions the file lacks go to `<out stem>.uniprot_missing.txt`.
- `construct_span.py` (`finalize --construct-caveats --xref-sources`) lists the labelled
  residues outside the SIFTS UniProt span of each chain.
- `class_balance.py` gives per-split zone shares, the k < 10 share, length, pi and the
  posterior at the cuts. `scored_g()` and `g_bins()` give G as scored (float64,
  4 decimals) and its bins, shared with `export_jsonl` and the threshold framework.
- **Score stamp:** `scored.py` writes and checks `<scored>/SCORED_BY.json`.
  - The stamp records the scoring code, the parser and the snapshot. The code hash
    leaves out the Parquet-only modules (`scored.NOT_SCORING_FILES`).
  - `check --require-clean` refuses scores of uncommitted code.
  - `package` copies the stamp into the MANIFEST, and the release names its scoring
    commit from it.
- Other helpers: `composition.py` (bound-complex classifier), `chezod_overlap.py`
  (CheZOD117/1325/1174 overlap flags), `paths.py`.

## Scripts
- `scripts/build_dataset.sh` — builds a release end to end from one commit: it scores
  the four tiers, runs the dataset chain, builds both Parquets with the calibration and
  finalizes.
  - It refuses scores without a matching `SCORED_BY.json` or scored by uncommitted code
    (unless `--allow-dirty`).
  - It stops early when the crosswalk's earlier test sets are missing under
    `--data-root`.
- `scripts/fetch_xref_sources.py`, `scripts/fetch_uniprot_sequences.py` — download the
  dated cross-reference sources and UniProt sequences (about 130 MB) with SHA-256
  manifests, once per release; the build itself never downloads.
- `scripts/filter_impact_report.py` — per-filter impact across all BMRB entries, as Markdown.
- `scripts/compare_lacs_bmrb.py` — checks the LACS port against BMRB's LACS reports
  (fetched by `scripts/download_lacs_reports.py`).
- `scripts/fetch_panav_bmrb.py` — PANAV offsets computed locally with `panav.jar`
  (about 10 min for 17k entries).
- `scripts/benchmark_rereferencing.py` — a synthetic benchmark of LACS against TriZOD
  offset recovery.
- `scripts/figures/paper/` — the manuscript and supplementary figures (README there).
- `scripts/manuscript/` — the paper's number files (`make_numbers.py` and helpers).
- `scripts/validation/` — the CheZOD reproduction and checks, and `rereferencing_ablation.py`.
  - `reproduce_chezod.py --score` writes the run stamp that `make_numbers` checks.
  - The other CheZOD checks: `verify_chezod_parsing.py`, `chezod_faithful_measure.py`,
    `build_chezod_test_subset.py`.
- `scripts/validation/threshold_calibration/` — the G-threshold calibration.
  - **X-ray labels** come from `xray/01_map_and_label.py`. It finds each chain's
    accessions by the release's evidence-tier walk without the MMseqs2 search, maps
    identical residues only (95 % identity, 50 % coverage) and reads the sequences
    from the release's UniProt file (`--uniprot-source`). It never downloads.
  - **hetNOE labels** come from `hetnoe/01_extract.py` → `02_join.py` → `03_select.py`.
  - `framework/compute.py` writes the calibration the Parquet metadata reads; it drops
    the chains of `excluded_chains.tsv`.
  - The other scripts: `disprot_tiers.py`, and shared helpers in `_common.py`.
- `scripts/rbmrb/` — the TriZOD vs rBMRB comparison (settings and run order in
  `rbmrb_common.py`).

## Tests
Tests live in `tests/`, one file per module or feature (`tests/test_<name>.py`). Some notes:
- The pipeline and regression tests need BMRB data: either `data/raw/bmrb_entries/`, or
  `TRIZOD_DATA_ROOT=<checkout holding data/>` (a worktree has no `data/`) together with
  `TRIZOD_BMRB_DIR=<snapshot>`.
  - `tests/test_full_dataset_regression.py` (`-m slow`) also needs
    `TRIZOD_REGRESSION_BUILD=<build under data/interim>`.
- After a scoring or parser change, regenerate the references with
  `python -m tests.test_pipeline_regression`.
- The release tests (`test_release_metadata`, `test_column_dictionary`,
  `test_class_balance`, `test_finalize`, `test_release_docs`) need `--with pyarrow`.
  `test_finalize` uses a synthetic bundle (`tests/_release_fixtures.py`).
  `test_release_docs` checks that version, licence and wording agree across the
  release documents.
- Tests that need an optional tool skip without it: Biopython in `test_align`, mmseqs
  in `test_uniprot_search`.
- `tests/test_fetch_uniprot_sequences.py` only checks that the script starts; it does
  not download.
- On macOS, forked LACS scoring inside pytest can crash; the multiprocessing path is
  tested through a subprocess (`test_emit_str_smoke`).

## Documentation
- `docs/pipeline.md` — the scoring pipeline.
- `docs/filtering.md` — the filters and their defaults per tier.
- `docs/potenci.md`, `docs/lacs.md` — the POTENCI and LACS modules.
- `docs/dataset/dataset-construction.md` — how the dataset is built.
- `docs/dataset/` — also the deposit templates, rendered by `trizod dataset finalize`:
  - `bundle-README.md`, `datasheet.md`, `CHANGELOG.md` and `VALIDATION_decisions.md`.
  - Type no counts into them.
  - Editing one changes what a rebuild of a published version renders.
- Generated files, not to be edited by hand:
  - `docs/dataset/columns.md`, generated by `build_parquet_dataset.py`;
  - `docs/dataset/sidechain-coverage.md`, generated by `scripts/sidechain_coverage.py`.

## Data (not committed)
- BMRB entries: `data/raw/bmrb_entries/`
- Scored tiers: `data/interim/scored/<tier>/scores.json`, read by `trizod dataset build`
  and the CheZOD validation scripts
- CheZOD reference: `data/external/chezod/protein_nmr_1325/`
- BMRB LACS reports: `data/external/bmrb_lacs/`
- PANAV offsets: `data/external/panav_offsets.json`
- External tools: `tools/` (e.g. `panav.jar`)

Committed test data: `tests/reference/` and `tests/quick_subset_ids.txt`.
