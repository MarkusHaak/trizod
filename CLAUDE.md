# TriZOD — Project Instructions

## Quick Start
- Package manager: `uv`
- Install: `uv sync --group dev`
- Run CLI: `uv run trizod --help`
- Run tests: `uv run --with pyarrow python -m pytest tests/ -v` (keep `python -m`: a bare `uv run --with pyarrow pytest` skipped the Parquet tests silently under uv 0.13.8)
- Lint: `uv run ruff check trizod/` and `uv run ruff format --check trizod/`

## Before Every Commit
1. `uv run ruff check trizod/ tests/`
2. `uv run ruff format --check trizod/ tests/`
3. `uv run --with pyarrow python -m pytest tests/ -v`
All three must pass.

## Architecture
- `trizod/cli/main.py` — Typer CLI entry point (`trizod = "trizod.cli.main:app"`): the bare `score` command (keeps the argparse flag names and the tier-preset resolution; a list option takes one value per flag, repeat the flag; `""` clears a keyword/cosolvent/physical-state list; `--no-offset-correction` means `--rereference-mode none`) plus the `trizod dataset ...` subcommands, which forward every argument, `--help` included, to the module's argparse (`DATASET_COMMANDS`).
- `trizod/trizod.py` — scoring orchestration: `run_scoring_pipeline()`, the `filter_defaults` DataFrame, `output_dataset()`, and the DataFrame-builders (`fill_row_data()`, `create_peptide_dataframe()`, `compute_scores_row()`), which take the parsed entries as the `bmrb_entries` argument or from the frame's `entry` column. Re-exports `trizod.pipeline`/`trizod.cache` names for backward compatibility; `python -m trizod.trizod` delegates to the CLI.
- `trizod/pipeline.py` — stateless pipeline functions: `find_bmrb_files()`, `load_bmrb_entries()`, `prefilter_dataframe()`, `postfilter_dataframe()`, `print_filter_losses()`, `compute_scores()`.
- `trizod/cache.py` — POTENCI prediction cache (`load_potenci_cache()`/`save_potenci_cache()`, content-addressed by seq+T+pH+ion, the pH-correction flag and `provenance.potenci_cache_version()`, the POTENCI code and tables).
- `trizod/io/` — I/O helpers: `fasta.py` (FASTA read/write) and `str_writer.py` (`write_rereferenced_str()`, re-referenced NMR-STAR emission).
- `trizod/bmrb/bmrb.py` — BMRB NMR-STAR file parsing (Entity, Assembly, SampleConditions, ShiftTable, BmrbEntry)
- `trizod/bmrb/membrane.py` — membrane-mimetic class table (regex → class, CMC, MW) and the per-sample rule behind `membrane_mimetic_sample`
- `trizod/bmrb/xrefs.py` — per-chain UniProt/PDB cross-references with provenance (`exact`/`author`/`sifts`/`unspecified`/`blast`), read straight from the NMR-STAR files by `scripts/build_parquet_dataset.py --bmrb-dir`; kept out of `bmrb.py` so it does not change `bmrb_parser_version()` (cache key)
- `trizod/bmrb/xref_sources.py` — dated external sources for the cross-references (BMRB–PDB match list, wwPDB SEQRES, SIFTS), SHA-256-verified against their `MANIFEST.json`; used via `build_parquet_dataset.py --xref-sources`. A chain lends a SIFTS accession from a PDB chain whose SEQRES matches it (`trizod.align`, ends not trimmed): matched = identical pairs + an X of the chain on its parent letter (while such X <= identical, an X at either end placed along the diagonal); coverage = matched / chain >= 90 %, identity = matched / longer first-to-last matched span >= 95 %; `chain_links()` and `ExternalSources.load_for()` give a chain's ranked links as the build uses them
- `trizod/bmrb/uniprot_source.py` — the dated UniProt sequence file (Swiss-Prot + every UniProtKB entry linked to a PDB or BMRB entry + the snapshot's own accessions; inactive accessions kept with their successors), SHA-256-verified against its `MANIFEST.json`
- `trizod/align.py` — the one pairwise aligner of the code base: `local_align()` (local Smith-Waterman, BLOSUM62 with X = 0, gap open 11 / extend 1, in numpy; of equal alignments the one Biopython's `PairwiseAligner` lists first; exact-substring shortcut) returns the aligned residue pairs and the score; `trim_ends()` drops mismatch-dominated ends. Used by `uniprot_map` (trimmed), `xref_sources` and `dataset/construct_span` (untrimmed), the X-ray calibration labels (via `uniprot_map.align`) and `figures/chezod.best`; outside the hashed scoring sources
- `trizod/bmrb/uniprot_map.py` — aligns a chain to each candidate accession (`trizod.align`, ends trimmed): keeps a linked accession at >= 80 % identity (over aligned pairs, ends trimmed) over >= 50 % of the chain or >= 30 residues, a search hit at >= 95 % over >= 50 %; `choose()` walks the evidence tiers, then the search, and returns the kept accessions plus each residue's 1-based UniProt position (null for tags/insertions); `choose_chain()` returns that choice with its kept source, for the build and the X-ray labels
- `trizod/dataset/uniprot_search.py` — MMseqs2 search of the chains without a kept link against the UniProt file; proposes candidates for `uniprot_map.choose()` (`uniprot_source` = `sequence`); `UniProtMapping`, the build's mapping (`choose_all` returns the choices and a frozen `MappingReport`: the `uniprot_sequences`/`uniprot_search` metadata and the missing list)
- `trizod/potenci/potenci.py` — POTENCI random coil shift predictions (public API: `get_pred_shifts()`)
- `trizod/scoring/scoring.py` — Z-score and G-score computation, offset correction (AIC-based global + 9-residue rolling window)
- `trizod/lacs/lacs.py` — LACS re-referencing: a port of BMRB's MATLAB program (`ord.m` for 13C/HA, `ordN.m` for N/HN); `docs/lacs.md` lists the remaining differences
- `trizod/dataset/` — dataset-build chain (see "Dataset Build" below)
- `trizod/figures/chezod.py` — CheZOD1325 loaders and per-entry comparison (no matplotlib), used by `scripts/figures/paper` and `scripts/validation`; `best()` takes the record with the most identical residues in the local alignment (`trizod.align`) and the ungapped offset most of them share
- `trizod/constants.py` — shared constants (BACKBONE_ATOMS, REFINED_WEIGHTS, AA mappings)

## Pipeline Flow
(orchestrated by `run_scoring_pipeline()` in `trizod/trizod.py`)
1. Parse args in `trizod/cli/main.py` (two-phase: tier preset via `--filter-defaults`, then per-filter overrides)
2. Find & load BMRB files → `pipeline.find_bmrb_files()` / `pipeline.load_bmrb_entries()` (pickle cache in `tmp/bmrb_entries/`)
3. Prefilter entries → `pipeline.prefilter_dataframe()` (applies all filter criteria from `filter_defaults`)
4. Compute scores → `compute_scores_row()` → `pipeline.compute_scores()` per entry (POTENCI predictions cached in `tmp/potenci/`, wSCS cached in `tmp/wSCS/`)
5. Post-filter (offset rejection) → `pipeline.postfilter_dataframe()`; entries exceeding `max-offset` are excluded or masked
6. Output results (JSON + optional CSV) via `output_dataset()` + `pipeline.print_filter_losses()` report

## Caching
- `--cache-dir` defaults to `./tmp`
- `tmp/bmrb_entries/` — pickled BmrbEntry objects, stamped with `provenance.bmrb_parser_version()` (a hash of `trizod/bmrb/bmrb.py` and `trizod/constants.py`, whose AA3TO1 builds `Entity.seq` at parse time) and the SHA-256 of their `.str` file; a pickle from other parsing code or another file is re-parsed and overwritten on load
- `tmp/potenci/` — POTENCI predictions as JSON (content-addressed by seq+T+pH+ion, the pH-correction flag and `potenci_cache_version()`)
- `tmp/wSCS/` — scored weighted chemical shifts as `.npz` (keyed by entry_id + shift table IDs + rereference mode + `scoring_cache_version()` (LACS, scoring, POTENCI code and tables, constants) + `bmrb_parser_version()` + a digest of the inputs (file hash, sequence, T, pH, ionic strength), so a code, parser or input change misses the cache)
- POTENCI cache is filter-independent (depends only on sequence + conditions), so re-runs with different filter settings are mostly cache hits

## Filtering
- 4 stringency tiers: `unfiltered`, `tolerant`, `moderate`, `strict`
- `filter_defaults` DataFrame in `trizod/trizod.py` defines defaults per tier
- Individual filters overridable via CLI args
- Condition rules (2026-11): `max-pressure-bar` (400 bar from tolerant up; unrecorded = ambient), `exclude-membrane-mimetic` (moderate + strict; class rule in `trizod/bmrb/membrane.py`, verdict in `membrane_mimetic_sample`), strict `ionic-strength-range` [0, 0.5] M, and the 273 K placeholder (`SampleConditions.get_temperature()`: exactly "273"/"273.0" K read as not deposited unless the entry text states 0 °C; flagged `temperature_placeholder`)
- The TriZOD test set is resolved against the strict pool (`trizod/dataset/testset.py`, `RESOLVE_TIER`). The pin (`trizod/dataset/pinned/TriZOD_test_set.fasta`, 397 chains = the v0.4.0–v0.4.2 test set without 16887_1_1_1, 30185_1_1_1 and 50862_1_1_1, dropped in v0.4.3 when they left strict) is a fixed list: the TriZOD test set has no version of its own (the dataset version identifies it; `release_info.TEST_SET_SINCE` = the version since which it is unchanged) and never shrinks silently. A pinned chain that leaves strict, meets the leakage criterion against CheZOD117, or nearly duplicates another test chain stops `trizod dataset test-set` with an error; a change to the list is deliberate (new pin + provenance, `TEST_SET_SINCE`, CHANGELOG). Nothing is set aside: no "retired" chains, no extra leakage targets
- `print_filter_losses()` (in `trizod/pipeline.py`) reports per-filter counts (filtered + uniquely filtered)
- See `docs/filtering.md` for full reference

## Re-Referencing and Offset Correction
- Two complementary systems for correcting systematic NMR referencing errors:
  1. **LACS** (`trizod/lacs/`) — port of BMRB's MATLAB LACS program (random-coil table of `ord.m`, pH >= 4 values at every pH). Works on all residues (structured + disordered). Integrated into scoring: `scoring.apply_lacs_correction()` is called from `get_offset_corrected_shifts()` and runs by default (`--rereference-mode both`, also active for `lacs`; skipped only for `potenci-only`/`none`).
  2. **POTENCI-based offset correction** (`scoring.py`) — uses POTENCI predictions as reference, AIC-based global offset + 9-residue rolling window. Integrated into scoring.
- LACS is designed to run BEFORE POTENCI comparison (corrects raw observed shifts)
- The POTENCI-based correction handles residual biases AFTER LACS
- LACS offsets are applied as fitted for C, CA, CB, HA, N and HN; HB never
- `REFINED_WEIGHTS` in `constants.py` are the constants of the CheZOD program (Nielsen & Mulder); how they were derived is not documented

## Conventions
- Python >=3.11, ruff for linting/formatting
- Scientific variable names allowed (T, pH, Ion, N, etc.) — see ruff ignore rules
- Always show staged files and proposed commit message, then wait for user approval before committing

## Dataset Build (`trizod dataset ...`)
The redundancy-reduced dataset (training separated from the test sets at the leakage
criterion below; never claim zero leakage) is built by a chain of subcommands
(modules in `trizod/dataset/`, orchestrated end-to-end by `scripts/build_dataset.sh`):
- `trizod dataset build` (`build.py`) — bound-complex removal + exact-sequence dedup + quality ranking → `final_dataset/`
- `trizod dataset test-set` (`testset.py`) — resolve the pinned TriZOD test set (a fixed list; CheZOD-disjoint at cluster level) and gate it (any pinned chain that no longer qualifies is an error: a new test-set version) → `testset/`
- `trizod dataset redundancy` (`redundancy.py`) — two-stage test-set leakage removal + mmseqs clustering → `mmseqs/`
- `trizod dataset representatives` (`representatives.py`) — override mmseqs cluster reps with the quality-best member
- `trizod dataset package` (`package_release.py`) — stage the package bundle (input of the Parquet) + MANIFEST + leakage gate
- `trizod dataset deploy` (`deploy_fasta.py`) — build the UdonPred-handoff FASTA (per-residue G-score labels)
- `trizod dataset export-jsonl` (`export_jsonl.py`) — the UdonPred v2 view of the release Parquet: `trizod_<tier>/{train,valid,test}.jsonl` (`id`, `x_0`, `y`; 999 = masked), cluster-seeded valid split, checked back against the Parquet
- `trizod dataset test-crosswalk` (`testset_crosswalk.py`) — every earlier TriZOD test set (Trizod348, v0.2.0, the pins, v0.3.0) against the final release, by exact sequence
- `trizod dataset finalize` (`finalize.py`) — assemble exactly the files to upload (11; Zenodo has no folders): the two Parquets (test sets = rows; resampling unit = column `test_component`), README/datasheet/CHANGELOG rendered from the `docs/dataset/` templates (keep them short), `columns.md`, `known_issues.tsv`, LICENSE, `croissant.json`, `SHA256SUMS`, and one deterministic archive `trizod_provenance_v<version>.zip` (`provenance/`: `MANIFEST.json`, `bmrb_files.sha256`, `class_balance.tsv`, `test_set/` pin record + CheZOD117 originals, crosswalk, similarity audits, known-issue inputs). Predictor-specific views (UdonPred JSONL, deploy FASTA) are not shipped. Deterministic; refuses an uncalibrated Parquet or one built without `--uniprot-source` (`--allow-uncalibrated` / `--allow-unmapped` for dry runs)
- Release identity: `release_info.py` — dataset version (0.4.3), test-set name ("TriZOD test set", no own version; `TEST_SET_SINCE` 0.4.3), licences (data CC BY 4.0, code MIT), the G cuts 0.15 / 0.35 / 0.70 (G >= t; metadata only, never label columns), the k >= 10 note, snapshot/calibration readers, and the dated build inputs relative to the data root (`UNIPROT_SOURCE`, `XRAY_LABELS`, `HETNOE_LABELS`) that `build_dataset.sh`, `framework/compute.py` and the X-ray script default to. `CITATION.cff`, `.zenodo.json` and `pyproject.toml` must agree with it (`tests/test_release_docs.py`)
- `class_balance.py` — per-split zone shares, k < 10 share, length, pi and posterior at the cuts (F33); `scored_g()` / `g_bins()`: G as scored (float64, 4 decimals) and its guarded bins, shared with export_jsonl and the threshold framework
- Parquet metadata + column dictionary: `scripts/build_parquet_dataset.py` (`table_metadata()`, `COLUMN_DOCS`; `--calibration <framework dir>`; `--write-column-dictionary docs/dataset/columns.md`)
- UniProt mapping: `build_parquet_dataset.py --uniprot-source data/external/uniprot/<date>` (`build_dataset.sh --uniprot-source`, default the 2026-12-02 folder) aligns every chain's candidate accessions (`xrefs.uniprot_tiers`, in `uniprot_ids` order), searches the chains left without one once (MMseqs2; `uniprot_source` = `sequence`) and fills `uniprot_identity`, `uniprot_coverage`, `uniprot_positions` (metadata `uniprot_sequences`, `uniprot_search`); accessions the file lacks go to `<out stem>.uniprot_missing.txt`
- `designed.py` — hand-curated designed-protein list (`data/designed_entities.tsv`, plus `data/design_class_exceptions.tsv`: chains left without a class on purpose) → the Parquet's `design_class`
- `construct_span.py` — `finalize --construct-caveats --xref-sources`: labelled residues outside the SIFTS UniProt span per chain (chain aligned to SEQRES with `trizod.align`, every pair counts, ends not trimmed; a residue outside the alignment is outside)
- Shared helpers: `composition.py` (bound-complex classifier), `mmseqs.py` (mmseqs wrappers; the leakage criterion: >= 30 % id over >= 80 % of either chain, >= 27 bits, searched in both directions), `chezod_overlap.py` (per-chain CheZOD117/1325/1174 overlap flags of the Parquet), `paths.py` (path resolution), `trizod/io/fasta.py`
- Leakage targets: the TriZOD test set and CheZOD117 (released chains + the 117 original SETH sequences in `data/external/chezod/seth_github/`), nothing else. `test-set` gates the pin (not strict, CheZOD117 overlap, within-test duplicate: an error, never a quiet removal); a test chain meeting the shared-construct criterion (`shared_constructs.py`) stops `finalize`
- Membrane-mimetic rule: `trizod/bmrb/membrane.py`; reviewed entries in `trizod/dataset/data/membrane_overrides.tsv`
- Curated exclusions: `trizod/dataset/data/excluded_chains.tsv`, read by `excluded.py` (outside the scoring hash) (chains with known wrong deposited shifts; `build` puts them in split `excluded` with the reason; a pinned test chain or a CheZOD117 chain listed there is an error)
- Score stamp: `trizod/dataset/scored.py` writes and checks `<scored>/SCORED_BY.json` (scoring code, parser, snapshot; the code hash leaves out the Parquet-only modules, `scored.NOT_SCORING_FILES`; `check --require-clean` refuses scores of uncommitted code); `package` copies it into the bundle MANIFEST, and the release names its scoring commit from it

## Scripts
- `scripts/build_dataset.sh` — build a release end to end from one commit (score the four tiers, dataset chain, both Parquets with calibration, finalize); refuses scores without a matching `SCORED_BY.json` stamp or scored by uncommitted code (unless `--allow-dirty`); stops early when the crosswalk's earlier test sets are missing under `--data-root`; step 2 builds the main table and the shift table in two processes side by side
- `scripts/fetch_xref_sources.py` — download the dated cross-reference sources into `data/external/xref_sources/<date>/` with a SHA-256 manifest (once per release; the build never downloads)
- `scripts/fetch_uniprot_sequences.py` — download the dated UniProt sequences into `data/external/uniprot/<date>/` (`--bmrb-dir` adds the snapshot's accessions, `--accessions` any the build reports missing); about 130 MB per release
- `scripts/filter_impact_report.py` — per-filter impact analysis across all BMRB entries, outputs markdown
- `scripts/compare_lacs_bmrb.py` — check the LACS port against BMRB's precomputed LACS reports (`scripts/download_lacs_reports.py` fetches them)
- `scripts/fetch_panav_bmrb.py` — compute PANAV offsets locally via panav.jar (~10 min for 17k entries)
- `scripts/benchmark_rereferencing.py` — synthetic benchmark comparing LACS vs TriZOD offset recovery
- `scripts/figures/paper/` — manuscript and supplementary figure generators (README there); `scripts/manuscript/` — the paper's number files (`make_numbers.py` and helpers)
- `scripts/validation/` — CheZOD reproduction / verification (`reproduce_chezod.py`, whose `--score` writes the run stamp make_numbers checks; `verify_chezod_parsing.py`, `chezod_faithful_measure.py`, `build_chezod_test_subset.py`), `rereferencing_ablation.py`
- `scripts/validation/threshold_calibration/` — G-threshold calibration: labels from `xray/01_map_and_label.py` (each chain's accessions from the release's evidence-tier walk, `xref_sources.chain_links` + `uniprot_map.choose_chain`, without the MMseqs2 search; residues mapped to UniProt with `uniprot_map.align`, identical residues only, 95 % identity / 50 % coverage; sequences from the release's dated UniProt file, `--uniprot-source`, default `data/external/uniprot/2026-12-02`; accessions it lacks are listed and skipped; no Biopython, no downloads) and `hetnoe/01_extract.py` -> `02_join.py` -> `03_select.py`; `framework/compute.py` writes the calibration the Parquet's metadata reads (it drops the chains of `excluded_chains.tsv`; label defaults `release_info.XRAY_LABELS`/`HETNOE_LABELS`, which `disprot_tiers.py` follows too); `disprot_tiers.py`; shared helpers in `threshold_calibration/_common.py`
- `scripts/rbmrb/` — TriZOD vs rBMRB comparison (settings and run order in `rbmrb_common.py`)

## Testing
- `tests/test_potenci.py` — POTENCI prediction accuracy and edge cases
- `tests/test_smoke.py` — CLI entrypoints, single-entry pipeline integration
- `tests/test_pipeline.py` / `tests/test_pipeline_regression.py` — pipeline integration + subset regression (require `data/`); after a scoring or parser change regenerate the references with `python -m tests.test_pipeline_regression`
- `tests/test_lacs.py` / `tests/test_lacs_integration.py` — LACS module + scoring integration
- `tests/test_rereference_modes.py` — re-referencing mode behaviour
- `tests/test_cli_imports.py` — CLI import surface + backward-compat re-exports
- `tests/test_fasta.py` — `trizod/io/fasta.py` helpers
- `tests/test_figures_import.py` — CheZOD helpers import
- `tests/test_scoring.py` — Z/G formulas, max-offset and the wSCS cache
- `tests/test_threshold_thrlib.py` / `tests/test_threshold_framework_inputs.py` / `tests/test_hetnoe_join.py` / `tests/test_sidechain_coverage_cache.py` — threshold-calibration framework, hetNOE join and side-chain coverage cache (synthetic inputs, no local data)
- `tests/test_str_writer.py` — re-referenced NMR-STAR emission
- `tests/test_xrefs.py` — UniProt/PDB cross-reference parsing, normalisation and which accessions reach `uniprot_ids`
- `tests/test_fetch_uniprot_sequences.py` — `scripts/fetch_uniprot_sequences.py` starts (`--help`, no download)
- `tests/test_align.py` — the shared aligner: BLOSUM62 table and alignments against Biopython (skip without it), ties, gaps, exact-substring shortcut, end trimming
- `tests/test_xref_sources.py` — dated external sources: manifest check, sequence matching, per-chain SIFTS assignment
- `tests/test_construct_span.py` — labelled residues outside the SIFTS UniProt span
- `tests/test_uniprot_source.py` / `tests/test_uniprot_map.py` / `tests/test_uniprot_search.py` — the UniProt file (manifest, inactive accessions, fetch against a fake REST service), the chain-to-UniProt mapping and tier choice, the MMseqs2 search (skips without mmseqs); `tests/test_parquet_uniprot.py` — the mapping in the release Parquet (`--uniprot-source`)
- `tests/test_bound_numbers.py` / `tests/test_paper_config.py` / `tests/test_fig5c_rows.py` / `tests/test_fig2b_panav.py` — manuscript number generators (bound_numbers, make_numbers helpers, texmacros, cys_numbers) and paper-figure helpers (build selection, caches, the build's MMseqs2, Fig. 4a/5c rows)
- `tests/test_xray_labels.py` / `tests/test_reproduce_chezod.py` / `tests/test_rbmrb_lacs.py` — X-ray labels take the release's tier walk; the CheZOD run stamp is written only by `--score`; rBMRB LACS numbers leave unfitted lists out and stop on a release fitted by other LACS code
- `tests/test_release_metadata.py` / `tests/test_column_dictionary.py` / `tests/test_class_balance.py` / `tests/test_finalize.py` / `tests/test_release_docs.py` — release identity in the Parquet metadata, the generated column dictionary, the class-balance table, the deposit assembly (synthetic bundle in `tests/_release_fixtures.py`) and version/licence/wording consistency (run with `uv run --with pyarrow`)
- `tests/test_membrane_mimetic.py` — membrane-mimetic class rule, entity-linked components, sample-level fallback, override table
- `tests/test_leakage_coverage.py` — leakage criterion, both search directions, bit floor, release gate (every train/redundant row)
- `tests/test_testset_gates.py` — the test-set gates: unresolved pinned sequence, CheZOD117 overlap, within-test duplicate (each an error asking for a deliberate change to the list)
- `tests/test_chezod_overlap.py` — CheZOD overlap flags
- `tests/test_sequence_alphabet.py` — trailing non-letters stripped, internal ones mapped to X
- `tests/test_chezod_equality.py` — CheZOD reproduction regression
- `tests/test_full_dataset_regression.py` — full-dataset regression (requires data/)
- Pipeline/regression tests require BMRB data in `data/raw/bmrb_entries/`, or `TRIZOD_DATA_ROOT=<checkout holding data/>` (a worktree has no `data/`) and `TRIZOD_BMRB_DIR=<snapshot>`; `tests/test_full_dataset_regression.py` (`-m slow`) needs `TRIZOD_REGRESSION_BUILD=<build under data/interim>`

## Documentation
- `docs/pipeline.md` — pipeline walkthrough
- `docs/potenci.md` — POTENCI module: origin, API, performance, internals
- `docs/lacs.md` — LACS module: algorithm, differences from MATLAB, API
- `docs/filtering.md` — filter descriptions and default values per stringency level
- `docs/dataset/` — `dataset-construction.md`; the deposit templates `bundle-README.md`, `datasheet.md`, `CHANGELOG.md` (rendered by `trizod dataset finalize`; type no counts into them); `columns.md` (generated column dictionary)
- `docs/archive/` — superseded / historical material
- Historical working snapshots are archived under `docs/archive/` (dated `260415/` … `260625/`)

## Data
- BMRB entries: `data/raw/bmrb_entries/` (not committed)
- Per-tier scored release: `data/interim/scored/<tier>/scores.json` (not committed) — consumed by `trizod dataset build` and the CheZOD validation scripts
- CheZOD reference: `data/external/chezod/protein_nmr_1325/` (not committed)
- BMRB LACS reports: `data/external/bmrb_lacs/` (not committed)
- PANAV offsets: `data/external/panav_offsets.json` (computed locally, not committed)
- Test reference: `tests/reference/` (committed); test subset IDs: `tests/quick_subset_ids.txt` (committed)
- External tools: `tools/panav.jar` (not committed, gitignored)
