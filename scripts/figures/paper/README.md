# Paper figures and numbers

These scripts make the artwork and the numbers of the TriZOD paper:

- `scripts/manuscript/make_numbers.py` writes `numbers.tex` (one `\newcommand` per
  quoted number) and `numbers_index.md`.
- `scripts/manuscript/threshold_numbers.py` writes `numbers_threshold.tex`, the numbers of
  the G-score threshold framework, from one framework run (`--framework-dir`) checked
  against the release it calibrates (`--release`).
- `scripts/manuscript/bound_numbers.py` writes `numbers_bound.tex`, the numbers of the
  bound-vs-unbound results (Fig. 4d, Supplementary Note 8 and the bound-chain clauses of
  Notes 2 and 7), in the style of `numbers_threshold.tex`. It imports the analysis of
  `fig4d_bound.py`, checks the build as the generators do and runs their MMseqs2. It writes
  only the numbers a document uses.
- The generators in this folder write the figure PDFs and their data tables.

Artwork is drawn at the draft's text width and placed at 1:1: 160 mm for full width
(`style_paper.W_DOUBLE`) and 78 mm for half width (`W_SINGLE`), with all text at 7 pt
(tick labels included), nothing below 6 pt and 8 pt bold panel letters. Colours follow one
meaning per entity in every figure (`style_paper.ENTITY`, `CAT`, `COND`, tier ramp; story
blueprint section 6.8). `make_numbers.py` reads the snapshot's
retrieval date from `BMRB_SNAPSHOT.json` in the raw snapshot directory
(`<root>/data/raw/bmrb_entries/`) and fails without it, so the paper never states a date the
snapshot cannot prove; the file is written when the snapshot is downloaded.

All of them **read one finished build** and **never run the scoring pipeline**. For the
generators the default is the build of record, the build behind the published dataset
v0.4.2 (bundle `trizod-2db6457` in `data/interim/rebuild-2026-11-24/`, release Parquets in
`data/release/trizod-dataset-v0.4.2/`) of the checkout that holds `data/`. Environment
variables select another build (see [Selecting the build](#selecting-the-build)); both the
generators and `make_numbers.py` take the choice from `paper_config.py`. The numbers
scripts have no default: `make_numbers.py` stops unless the four build variables are set,
and `threshold_numbers.py` needs `--framework-dir` and `--release` (or
`TRIZOD_THRESHOLD_FRAMEWORK_DIR` and `TRIZOD_RELEASE_DIR`).

There are two exceptions. Supplementary Fig. S6c re-scores 150 sampled chains with the
released `get_offset_corrected_shifts()`, and Fig. 4d re-scores its case chains, each in a
pyarrow-free subprocess. That happens only when the cache misses (it is keyed by the scoring
code) or `--recompute` / `--refresh` is given.

## Running them

Run everything from the code checkout with the `figures` extra and pyarrow:

```bash
# first the build: the four build variables and the others of "Selecting the build",
# e.g. from the build's env script (source it here: it may set OUT itself)
DRAFT=/path/to/manuscript-draft          # the LaTeX draft
NUM="$DRAFT/numbers"                     # numbers.tex and the other numbers_*.tex
OUT="$DRAFT/Figures/paper"               # figure PDFs + data sub-folders
RUN="uv run --extra figures --with pyarrow python"

# 1. numbers first (make_numbers writes two Fig. 4 tables to <--fig-dir>/fig3_data;
#    without --fig-dir: <manuscript>/Figures/paper when --out-dir is <manuscript>/numbers)
$RUN scripts/manuscript/make_numbers.py --out-dir "$NUM" --fig-dir "$OUT"
$RUN scripts/manuscript/bound_numbers.py --out-dir "$NUM"
$RUN scripts/manuscript/threshold_numbers.py --framework-dir "$TRIZOD_THRESHOLD_FRAMEWORK_DIR" \
    --release "$TRIZOD_RELEASE_DIR" --out "$NUM/numbers_threshold.tex"

# 2. then the figures (any order): main Figs. 1-5, then the Supplementary Figures
for g in fig1b_record fig1c_scale fig2_composition fig2c_chezod fig2a_kpaired \
         fig1a_ubiquitin fig3b_conditions fig3a_reliability fig4b_pair fig3c_split \
         supp_s10_baselines \
         supp_s2_gscore_theory supp_s3_filter_losses supp_s4_conditions \
         supp_s5_composition supp_s6_rereferencing supp_s7_replicates \
         supp_s8_replicate_gallery supp_s12_failure_cases supp_s15_shift_companion \
         supp_s16_mad_flag supp_s17_chezod_reproduction fig2b_panav \
         fig4d_bound; do
    $RUN scripts/figures/paper/$g.py --out-dir "$OUT"
done

# 3. numbers again (some macros read the figures' data tables), then the TikZ pieces
#    (Fig. 1a: fig1a_overview.tex is \input by the draft; Suppl. Fig. S1: compile S1.tex)
```

On the 2026-11-11 build the whole chain, LaTeX passes included, was scripted in
`reports/story/regen_v2.sh` of the code worktree.

Run the numbers first. `make_numbers.py` imports the figure modules and calls their
analysis functions, so the prose and the artwork quote the same analysis. It also fills
three caches that the figures reuse: the raw scan, the PANAV loop map and the S6c recovery.

### Arguments

- **`--out-dir` (required).** Every generator takes it; nothing has a default output
  location. PDFs go into it, and data tables go into its `source_data/`, `fig3_data/` and
  `suppfigs_{a,b,c}_data/` sub-folders. Point it at a scratch directory to check a change
  without touching the draft.
- **Data root.** By default this is `data/interim/rebuild-2026-11-24/root` of the checkout
  that holds `data/` (the code checkout, or the first parent that has `data/interim/build`,
  so a git worktree uses the main checkout's `data/`). To override it:
  - generators: set `TRIZOD_DATA_ROOT`;
  - `make_numbers.py`: pass `--root` (or set `TRIZOD_DATA_ROOT`).

  Another root needs the four build variables below as well; `make_numbers.py` needs them
  always.
- **Previews.** Set `TRIZOD_FIG_PREVIEW_DIR` to also write PNG previews there.

### Selecting the build

`paper_config.resolve()` decides the build for the generators (`style_paper.py`) and for
`make_numbers.py`, so the artwork and the prose always describe one build. For the
generators every variable is optional (`make_numbers.py` needs the four build variables);
unset, the build of record is read: the build behind the published dataset v0.4.2,
the one `env_2026-12-01.sh` selects (`RB` = `<checkout>/data/interim/rebuild-2026-11-24`,
`paper_config.RECORD_*`). A default build whose Parquet is not the dataset version of
`trizod/dataset/release_info.py` stops the generators: after a new version, point the
`RECORD_*` constants at its build (or select it with the variables). A build selected by the
variables may be an older one; it gets a note.

| Variable | What it points at | Default |
|---|---|---|
| `TRIZOD_DATA_ROOT` | root holding `data/raw`, `data/external`, `data/interim/chezod_verification` and `tmp/` (`make_numbers.py`: `--root`) | `$RB/root` |
| `TRIZOD_BUILD_DIR` | build directory: `final_dataset/`, `testset/`, `mmseqs/` | `<root>/data/interim/build` |
| `TRIZOD_RELEASE_DIR` | `trizod_dataset.parquet`, `trizod_shifts.parquet` (`threshold_numbers.py`: `--release`) | `<checkout>/data/release/trizod-dataset-v0.4.2` |
| `TRIZOD_BUNDLE` | release bundle: `MANIFEST.json`, `scores/`, `train/`, `test/` | `$TRIZOD_BUILD_DIR/release_bundle/trizod-dataset-2026-11` |
| `TRIZOD_REBUILD_LOG` | build log with the four `print_filter_losses()` reports | `$RB/rebuild_2026-11-24_with_scoring.log` |
| `TRIZOD_PKL_DIR` | the build's BmrbEntry pickle cache (`make_numbers.py` and `supp_s3_filter_losses.py`) | `<root>/tmp/bmrb_entries` |
| `TRIZOD_DRAW_DIR` | the 2026-08-11 test-set draw (`_tmp/`, `TriZOD_test_set_clu.tsv`; `make_numbers.py` only). A rebuild re-resolves the pinned set without redrawing it, so the draw stays in the build that drew it | `$TRIZOD_BUILD_DIR/testset` when it holds `_tmp/`, else `<checkout>/data/interim/build/testset` |
| `TRIZOD_CHEZOD_VER` | the CheZOD1325 reproduction run, LACS off: `trizod_potenci_only.json`, `reproduce_summary.json`, `summary.json`, `per_entry.csv` (`make_numbers.py`, `fig2c_chezod.py`, `supp_s17_chezod_reproduction.py`; `paper_config.Build.chezod_ver`). The paper's run: `<checkout>/data/interim/chezod_verification_2026-11-28/snapshot_2026-11-11` (2026-11-28, before the v0.4.3 scoring changes; set in `env_2026-11-24.sh`). `make_numbers.py` marks the run's macros STABLE only when its `RUN_INFO.json` records the current code's `scoring_cache_version` and `bmrb_parser_version` and the SHA-256 of its `trizod_potenci_only.json` (`potenci_only_sha256`; `scripts/validation/reproduce_chezod.py --score` writes them when it scores the run), else PREVIEW | that run for the build of record, else `<root>/data/interim/chezod_verification` |
| `TRIZOD_REREF_ABLATION` | the re-referencing ablation (unfiltered tier rescored with `--rereference-mode` none, potenci-only and lacs; `scripts/validation/rereferencing_ablation.py`): `results.json` and the per-mode tables that Suppl. Fig. S6d (`supp_s6_rereferencing.py`) and `scripts/manuscript/ablation_numbers.py` read; S6 drops panel d when the folder is missing | `<checkout>/data/interim/rereferencing-ablation-2026-11-28` |
| `TRIZOD_THRESHOLD_FRAMEWORK_DIR` | the threshold framework run (`supp_s20_threshold.py`; `paper_config.framework_dir`; `threshold_numbers.py`: `--framework-dir`). A build selected by the four build variables must name its own run, or S20 stops | `<checkout>/data/interim/threshold-framework-2026-11-24` (`threshold_numbers.py`: none) |
| `TRIZOD_MMSEQS` | the MMseqs2 binary of `fig1c`, `fig3c`, `S8`, `S10` (CheZOD117 components), `fig4d`, `make_numbers.py` and `bound_numbers.py` (`paper_config.mmseqs_exe`); it must be the version the bundle's `MANIFEST.json` records, or the generator stops | `tools/mmseqs-18-8cc5c` of the data root or the checkout, else `mmseqs` on `PATH` |
| `TRIZOD_CACHE_DIR` | where the caches below go (and `make_numbers.py --work-dir`) | `tmp/` of the code checkout |

The four build variables (`TRIZOD_BUILD_DIR`, `TRIZOD_RELEASE_DIR`, `TRIZOD_BUNDLE`,
`TRIZOD_REBUILD_LOG`) go together: setting some but not all of them, or another data root
without them, stops with an error, so a partial override never mixes two builds. The release
label and pipeline version come from the bundle's `MANIFEST.json` (`style_paper.RELEASE`,
`style_paper.PIPELINE`).

### G-score cuts and split values

The three G-score cuts are set in `paper_config.py` only: `G_ORD` (ordered below, 0.15),
`G_DIS` (the binary cut, 0.35) and `G_CONF` (confidently disordered from, 0.70), with the
convention "disordered at G >= cut". `style_paper` re-exports them for the generators;
`make_numbers.py` and `threshold_numbers.py` import them, and `threshold_numbers.py` and
`supp_s20_threshold.py` stop when the calibration framework was run with other values. A
recalibration changes the one line there. The same module names the release's split values:
`TEST_SPLITS` (`test_trizod`, `test_chezod117`) are never training. Releases from the
2026-11-17 build on also carry `membrane_mimetic_sample` and `temperature_placeholder`
(v0.4.1 drops the derived `high_pressure`); `style_paper.load_main` raises for a column the
release lacks, and `style_paper.membrane_sample` is the one "membrane-mimetic sample" rule
(`membrane_mimetic` names classes, a sub-CMC additive included, so
`membrane_mimetic.notna()` does not mean a membrane sample).

Float32 release columns (G-scores up to v0.4.2, pH, temperature, offsets) are read through
`style_paper.widen` / `style_paper.arr`, which return the stored decimal value: a G stored as
0.35 passes `G >= G_DIS`, as the same G read from `scores.json` does. Condition differences
go through `style_paper.abs_diff` (rounded), so pH 6.8 and 6.6 are 0.2 apart.

Example, the build of record named by the variables (what `make_numbers.py` needs; the
paper's environment script `env_2026-12-01.sh` sets these and more):

```bash
T=/path/to/trizod                                  # the checkout holding data/
RB=$T/data/interim/rebuild-2026-11-24
export TRIZOD_DATA_ROOT=$RB/root
export TRIZOD_BUILD_DIR=$RB/root/data/interim/build
export TRIZOD_RELEASE_DIR=$T/data/release/trizod-dataset-v0.4.2
export TRIZOD_BUNDLE=$TRIZOD_BUILD_DIR/release_bundle/trizod-dataset-2026-11
export TRIZOD_REBUILD_LOG=$RB/rebuild_2026-11-24_with_scoring.log
export TRIZOD_THRESHOLD_FRAMEWORK_DIR=$T/data/interim/threshold-framework-2026-11-24
# then the commands above, unchanged
```

### Caches and tools

- **Caches.** Derived intermediates are cached in the git-ignored `tmp/` of the code
  checkout (or `$TRIZOD_CACHE_DIR`):
  - `tmp/manuscript_numbers/`
  - `tmp/paper_figures/` (raw scan and deposited conditions, one file per raw snapshot;
    entry authors, S3 cosolvent groups)
  - `tmp/paper_figs/` (PANAV loop map, S6c recovery, S8 case search, CheZOD117 components)
  - `tmp/fig1c_mmseqs/`
  - `tmp/fig3c_split/`
  - `tmp/bound_numbers/` (Fig. 4d, S23, `bound_numbers.py`)

  Every cache is keyed by its inputs (`paper_config.keyed_json` / `input_key`): the
  snapshot's `BMRB_SNAPSHOT.json`, the build's `MANIFEST.json` or the release Parquets
  (`paper_config.release_digest`), the code that computes it (for the recovery experiment,
  the scoring code), and the MMseqs2 inputs, options and version. A cache written for other
  inputs is recomputed, never reused, so one cache folder serves every build. To force a
  recompute, pass `--refresh` (`make_numbers`, `fig2_composition`, `fig3c`, `S8`, `fig4d`)
  or `--recompute` (`S6`), or delete the cache.
- **MMseqs2.** The generators, `make_numbers.py` and `bound_numbers.py` use
  `paper_config.mmseqs_exe` (`TRIZOD_MMSEQS`, else `tools/mmseqs-18-8cc5c` of the data root
  or the checkout, else `mmseqs` on `PATH`) and stop unless it is the version the bundle's
  `MANIFEST.json` records.

## What each script makes

Outputs are relative to `--out-dir`. Inputs are relative to the data root. "Parquet" means
the release `trizod_dataset.parquet`, and "tiers" means the bundle's per-tier
`scores/<tier>/scores.json`.

Figure map of the draft (story blueprint, 12 Nov 2026): five main figures and Table 1.
The script names keep the earlier numbering until the layout is frozen (then one rename
commit); the output names already follow the new numbering.

| Display item | Panels | Script (output) |
|---|---|---|
| Fig. 1 | a pipeline overview | TikZ `fig1a_overview.tex` in the draft (macros from `numbers.tex`) |
| | b one chain record | `fig1b_record.py` (`fig1b.pdf`) |
| | c scale against CheZOD1325 | `fig1c_scale.py` (`fig1c.pdf`) |
| Table 1 | obstacle, remedy, columns | LaTeX only (`sections/table1.tex`) |
| Fig. 2 | a pH x temperature, b annotations per tier, c shifts by atom type (scoring atoms vs other atoms), d repeated measurements | `fig2_composition.py` (`fig2_composition.pdf`) |
| Fig. 3 | a ubiquitin | `fig1a_ubiquitin.py` (`fig3a_ubiquitin.pdf`) |
| | b same residue, different shift count | `fig2a_kpaired.py` (`fig3b_kpaired.pdf`) |
| | c CheZOD reproduction | `fig2c_chezod.py` (`fig3c_chezod.pdf`) |
| Fig. 4 | a conditions | `fig3b_conditions.py` (`fig4a.pdf`) |
| | b size against agreement per tier | `fig3a_reliability.py` (`fig4b.pdf`) |
| | c one single-study pair (full width) | `fig4b_pair.py` (`fig4c.pdf`) |
| Fig. 5 | a held-out chains vs training, b disorder per set | `fig3c_split.py` (`fig5a_split.pdf`, `fig5b_disorder.pdf`) |
| | c baselines against the replicate ceiling | `supp_s10_baselines.py` (`fig5c_baselines.pdf`) |

Retired on 12 Nov 2026: Suppl. Fig. S19 (Fig. 4d until 18 Nov 2026, now Suppl. Fig. 21, still
`fig4d.pdf` from `fig3b_conditions.py`) and Suppl. Table T13 (now Table 1).

| Script | Makes | Main inputs | Data written |
|---|---|---|---|
| `scripts/manuscript/make_numbers.py` | `numbers.tex`, `numbers_index.md` (in `--out-dir`) | the whole build, CheZOD, PANAV, raw BMRB, the build's `tmp/bmrb_entries`, `docs/filtering.md` | registry dump in `--work-dir` |
| `scripts/manuscript/threshold_numbers.py` | `numbers_threshold.tex` (`--out`) | `results.json` of the framework run (`--framework-dir`), the release's calibration metadata (`--release`) | |
| `fig1b_record.py` | Fig. 1b (`fig1b.pdf`), anatomy of one chain record: shift, side-chain, k and G tracks plus a key-value card; the chain is chosen by a fixed rule (`select_example`) | Parquet, shifts Parquet, raw-scan cache (optional check that the card's conditions were deposited) | `source_data/fig1b.csv`, `fig1b_rule.csv` |
| `fig1c_scale.py` | Fig. 1c (`fig1c.pdf`), TriZOD vs CheZOD1325 in chains, residues and clusters | Parquet, CheZOD1325 + CheZOD117 sequences, MMseqs2 | `source_data/fig1c.csv` |
| `fig2_composition.py` | Fig. 2a-d (`fig2_composition.pdf`): pH x temperature with tier windows, annotations per tier, shifts by atom type, repeated measurements (`--refresh` re-reads the raw condition rows; a new snapshot rescans by itself, the scan cache is keyed by `BMRB_SNAPSHOT.json`) | Parquet, shifts Parquet, tiers, raw scan | `source_data/fig2{a,b,c,d}*.csv`, `fig2_summary.json` |
| `fig2c_chezod.py` | Fig. 3c (`fig3c_chezod.pdf`), MAE vs CheZOD1325 without and with LACS (`--potenci-only PATH`) | CheZOD1325, the LACS-off run `$TRIZOD_CHEZOD_VER/trizod_potenci_only.json` (the release-code run of 2026-11-28; `--potenci-only PATH` reads another), unfiltered tier | `source_data/fig3c_chezod.csv` |
| `fig2a_kpaired.py` | Fig. 3b (`fig3b_kpaired.pdf`), within-residue shift-count test (`--replot` redraws from the CSV) | Parquet | `source_data/fig3b_kpaired.csv` |
| `fig1a_ubiquitin.py` | Fig. 3a (`fig3a_ubiquitin.pdf`), ubiquitin Z/G profiles of the native-condition chains | Parquet, tiers, raw BMRB (ubiquitin entries) | `source_data/fig3a_ubiquitin*.csv` |
| `fig3b_conditions.py` | Fig. 4a (`fig4a.pdf`), same vs different conditions; Suppl. Fig. 21 (`fig4d.pdf`), annotations of the chains strict filtering removes | Parquet, tiers, raw scan | `source_data/fig4a.csv`, `fig4d.csv`; `fig3_data/fig3b*` |
| `fig4b_pair.py` | Fig. 4c (`fig4c.pdf`, full width), the top single-study one-factor pair (`fig3_replicates.one_factor_pairs`) | Parquet, raw scan (deposited conditions, through `fig3_replicates`) | `source_data/fig4b_profiles.csv`, `fig4b_pairs.csv` (Suppl. Table T14) |
| `fig3a_reliability.py` | Fig. 4b (`fig4b.pdf`), size against replicate agreement per tier | Parquet, tiers, train FASTAs | `source_data/fig4b.csv`; `fig3_data/fig3a*` |
| `fig3c_split.py` | Fig. 5a (`fig5a_split.pdf`, held-out chains vs training) and Fig. 5b (`fig5b_disorder.pdf`, disorder content per set) | bundle test/train FASTAs, tiers, MMseqs2 | `fig5_data/fig5a_points.csv`, `fig5b_disorder_classes.csv`, `fig5ab_numbers.json` |
| `supp_s10_baselines.py` | Fig. 5c (`fig5c_baselines.pdf`, `draw_main`) and Suppl. Fig. S10 (`S10.pdf`), baselines and headroom; Fig. 5c CIs resample homology components (`test_component`; CheZOD117 components computed with MMseqs2) | Parquet, tiers, MMseqs2 | `suppfigs_b_data/S10_*`, `fig5_data/fig5c_*` |
| `fig2b_panav.py` | Suppl. Fig. S18 (`S18.pdf`), offsets vs PANAV, LACS shares | Parquet, `external/panav_offsets.json`, raw BMRB | `source_data/S18_*.csv` |
| `fig4d_bound.py` | Fig. 4d (`fig4d_bound.pdf`; `fig4d.pdf` is the flags figure of `fig3b_conditions.py`), bound chains: free (solid) and bound (dashed) G profiles of four coupled-folding cases and the fuzzy ProTα:H1 control, and the direction of confident switches against unbound replicates (`--refresh`) | Parquet + shifts Parquet, raw BMRB entity records (`TRIZOD_RAW_BMRB`, default `data/raw/bmrb_entries_2026-11-11`), MMseqs2 (`TRIZOD_MMSEQS`); re-scores the case chains in a pyarrow-free subprocess; caches keyed on their inputs and the scoring code | `fig4_data/fig4d_*.csv`, `fig4d_numbers.json` |
| `scripts/manuscript/bound_numbers.py` | `numbers_bound.tex` (in `--out-dir`) | as `fig4d_bound.py`, plus the release's `known_issues.tsv` (`TRIZOD_KNOWN_ISSUES`, default: the one next to a byte-identical Parquet) | full dump `numbers_bound.json` in `$TRIZOD_CACHE_DIR/bound_numbers/` |
| `supp_s2_gscore_theory.py` | Suppl. Fig. S2, G-score theory | Parquet, `trizod.scoring` functions | `suppfigs_b_data/S2_summary.json` |
| `supp_s3_filter_losses.py` | Suppl. Fig. S3, filter losses per tier (cosolvent synonyms pooled) | the build log, the build's pickles (`TRIZOD_PKL_DIR`) | `suppfigs_a_data/S3_filter_losses.csv`, `S3_cosolvent_groups.csv` |
| `supp_s4_conditions.py` | Suppl. Fig. S4, sample conditions (ionic strength, pressure, physical state; pH, temperature and annotations moved to Fig. 2) | Parquet (`pressure_bar` too), tiers, raw scan, `filter_defaults` (tier ranges, read in a child process) | `suppfigs_a_data/S4_*` |
| `supp_s5_composition.py` | Suppl. Fig. S5, composition | Parquet, tiers, raw scan | `suppfigs_a_data/S5_*` |
| `supp_s6_rereferencing.py` | Suppl. Fig. S6, re-referencing (`--recompute`) | Parquet + shifts Parquet, the unfiltered tier (residual offsets of panel a: the Parquet nulls those a tolerant record rejected), `external/bmrb_lacs/`, the re-referencing ablation (`TRIZOD_REREF_ABLATION`) | `suppfigs_c_data/S6*` |
| `supp_s7_replicates.py` | Suppl. Fig. S7, replicate analyses | Parquet, tiers | `suppfigs_b_data/S7_*` |
| `supp_s8_replicate_gallery.py` | Suppl. Fig. S8, replicate gallery (`--refresh`) | Parquet, MMseqs2 | `suppfigs_c_data/S8_*` |
| `supp_s12_failure_cases.py` | Suppl. Fig. S12, failure cases | Parquet + shifts Parquet, tiers | `suppfigs_b_data/S12_*` |
| `supp_s15_shift_companion.py` | Suppl. Fig. S15, shift companion table | shifts Parquet, Parquet, tiers | `suppfigs_a_data/S15*` |
| `supp_s16_mad_flag.py` | Suppl. Fig. S16, MAD far-outlier flag | shifts Parquet, Parquet, tiers | `suppfigs_a_data/S16*` |
| `supp_s17_chezod_reproduction.py` | Suppl. Fig. S17, CheZOD reproduction | CheZOD1325, the LACS-off run `$TRIZOD_CHEZOD_VER/trizod_potenci_only.json`, unfiltered tier | `suppfigs_b_data/S17_*` |

### Modules that are not generators

- `style_paper.py` holds the shared style, paths and loaders, plus `--out-dir` handling.
- `fig3_replicates.py` holds the replicate analyses behind Figs. 4a-d, S7 and the
  single-study pairs (`one_factor_pairs`, Fig. 4b and Suppl. Table T14).
- `release_stats.py` counts repeated measurements of exact sequences (Fig. 2d; the R2 and R7
  macros) and checks the ubiquitin selection rule of Fig. 3c.
- `paper_raw_scan.py` is the raw NMR-STAR scan behind Fig. 2a, S4 and S5 and the deposited
  condition flags. Run it alone to rebuild its cache (`--refresh`).

These panels are not made here: Fig. 1a and Suppl. Fig. S1 are TikZ (`fig1a_overview.tex`,
`S1.tex` in the draft's `Figures/paper/`). Suppl. Figs. S9, S11, S13 and S14 are still
placeholders in the draft.

## Manuscript utilities (`scripts/manuscript/`)

These only read the draft:

- `supp_citation_order.py --draft <draft>`
- `wordcount.py <draft> <scratch-out>`, which needs `texcount`.

Both run with plain `python3`.
