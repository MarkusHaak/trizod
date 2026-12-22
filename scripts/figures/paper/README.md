# Paper figures

The scripts in this folder draw the main and supplementary figures of the TriZOD paper.
Each one reads one finished build and writes a vector PDF plus the plotted values as
tables. None of them runs the scoring pipeline; the few exceptions are listed under
[Caveats](#caveats). The numbers the text quotes come from `scripts/manuscript/`, which
calls the same analysis functions, so prose and artwork always describe one analysis.

## Regenerating the figures

### Environment

Run every script from the code checkout with the `figures` extra and pyarrow:

```bash
uv run --extra figures --with pyarrow python scripts/figures/paper/<script>.py --out-dir <dir>
```

- **`--out-dir` (required).** PDFs go into it, data tables into its sub-folders
  `source_data/`, `fig3_data/`, `fig4_data/`, `fig5_data/` and `suppfigs_{a,b,c,d}_data/`.
  For the paper this is the draft's figure folder in the private `publication/` repository
  (`publication/manuscript/Figures/paper`, a link to `Figures/`). Point it at a scratch
  folder to check a change without touching the draft.
- **Previews.** Set `TRIZOD_FIG_PREVIEW_DIR` to also write PNG previews there.
- **MMseqs2.** Scripts that search sequences use the build's MMseqs2 version
  (18-8cc5c for the build of record); see [Caveats](#caveats).

### Run order

Run the number scripts and the figure scripts. Neither reads the other's output, so the
order does not matter:

```bash
# select the build first (see "Selecting the build"); make_numbers.py has no default
DRAFT=/path/to/publication/manuscript    # the LaTeX draft
NUM="$DRAFT/numbers"                     # numbers.tex and the other numbers_*.tex
OUT="$DRAFT/Figures/paper"               # figure PDFs and data sub-folders
RUN="uv run --extra figures --with pyarrow python"

# 1. numbers
$RUN scripts/manuscript/make_numbers.py --out-dir "$NUM" --fig-dir "$OUT"
$RUN scripts/manuscript/bound_numbers.py --out-dir "$NUM"
$RUN scripts/manuscript/s23_numbers.py --out-dir "$NUM"
$RUN scripts/manuscript/threshold_numbers.py --framework-dir "$TRIZOD_THRESHOLD_FRAMEWORK_DIR" \
    --release "$TRIZOD_RELEASE_DIR" --out "$NUM/numbers_threshold.tex"

# 2. figures (any order)
for g in fig1b_record fig1c_scale fig2_composition fig1a_ubiquitin fig2a_kpaired \
         fig2c_chezod fig3b_conditions fig3a_reliability fig4b_pair fig4d_bound fig4_membrane \
         fig3c_split supp_s10_baselines supp_s2_gscore_theory supp_s3_filter_losses \
         supp_s4_conditions supp_s5_composition supp_s6_rereferencing supp_s7_replicates \
         supp_s8_replicate_gallery supp_s12_failure_cases supp_s15_shift_companion \
         supp_s16_mad_flag supp_s17_chezod_reproduction fig2b_panav supp_s20_threshold \
         supp_s23_bound_trend supp_s27_bound_profiles; do
    $RUN scripts/figures/paper/$g.py --out-dir "$OUT"
done

# 3. compile the TikZ pieces in the draft (Fig. 1a: fig1a_overview.tex; Suppl. Fig. S1: S1.tex)
```

`make_numbers.py` imports the figure modules and calls their analysis functions. On the
way it fills three caches the figures reuse (the raw scan, the PANAV loop map and the S6c
recovery run) and writes two Fig. 4 tables to `<--fig-dir>/fig3_data/`. Without
`--fig-dir`, that folder is `<manuscript>/Figures/paper` when `--out-dir` is
`<manuscript>/numbers`. The other `numbers_*.tex` generators in `scripts/manuscript/`
(`ablation_numbers.py`, `cys_numbers.py`, `disprot_numbers.py`) do not use the figure code.

### The build of record

By default the figure scripts read the build of record: the build behind the published
dataset v0.4.3. `paper_config.py` names it, and `RECORD_TAG` moves every dated folder below to the
next build in one edit.

| Constant | Value | Meaning |
|---|---|---|
| `BUILD_OF_RECORD` | `trizod-af777c4` | pipeline version of the bundle |
| `RECORD_VERSION` | `0.4.3` | its dataset version |
| `RECORD_TAG` | `2026-12-03b` | date tag of the build and of the analysis runs on it |
| `RECORD_NAME` | `rebuild-2026-12-03b` | build folder `<checkout>/data/interim/<RECORD_NAME>/` (`RECORD_DIR`): `root/`, `build.log` (`RECORD_LOG`) |
| `RECORD_BUNDLE` | `trizod-dataset-0.4.3` | bundle folder under `<build>/release_bundle/` |
| `RECORD_RELEASE` | `release/trizod-dataset-v0.4.3` | the release Parquet pair |
| `RECORD_CHEZOD` | `interim/chezod_verification_2026-12-03b/snapshot_2026-11-11` | CheZOD1325 reproduction run, LACS off |
| `RECORD_FRAMEWORK` | `interim/rebuild-2026-12-03b/calibration` | G-score threshold framework run |
| `RECORD_ABLATION` | `interim/rereferencing-ablation-2026-12-03b` | re-referencing ablation |
| `RECORD_RBMRB` | `interim/rbmrb-compare-2026-12-03b` | rBMRB comparison (`scripts/rbmrb/`) |

The last five paths are relative to `<checkout>/data`. `<checkout>` is the first of the
code checkout and its parent folders that holds `data/interim/build`, so a git worktree
uses the main checkout's `data/`. The snapshot part of `RECORD_CHEZOD` (`snapshot_2026-11-11`) does not
follow `RECORD_TAG`.

### Selecting the build

`paper_config.resolve()` picks the build for the figures (through `style_paper.py`) and for
`make_numbers.py`, so artwork and prose never read two builds. For the figures every
variable below is optional; unset, the build of record is read.

| Variable | Points at | Default |
|---|---|---|
| `TRIZOD_DATA_ROOT` | data root: `data/raw`, `data/external`, `tmp/` (`make_numbers.py --root`) | `<RECORD_DIR>/root` if present, else the checkout |
| `TRIZOD_BUILD_DIR` | build: `final_dataset/`, `testset/`, `mmseqs/` | `<root>/data/interim/build` |
| `TRIZOD_RELEASE_DIR` | `trizod_dataset.parquet`, `trizod_shifts.parquet` (`threshold_numbers.py --release`) | `<checkout>/data/<RECORD_RELEASE>` |
| `TRIZOD_BUNDLE` | release bundle: `MANIFEST.json`, `scores/`, `train/`, `test/` | `<build>/release_bundle/<RECORD_BUNDLE>` |
| `TRIZOD_REBUILD_LOG` | build log with the four `print_filter_losses()` reports | `<RECORD_DIR>/build.log` |
| `TRIZOD_PKL_DIR` | the build's BmrbEntry pickles (`make_numbers.py`, S3) | `<root>/tmp/bmrb_entries` |
| `TRIZOD_DRAW_DIR` | the test-set draw: `_tmp/`, `TriZOD_test_set_clu.tsv` (`make_numbers.py` only; a rebuild re-resolves the pinned set without redrawing it) | the first of `<build>/testset` and `<root>/data/interim/build/testset` that holds `_tmp/`, else `<checkout>/data/interim/build/testset` |
| `TRIZOD_CHEZOD_VER` | CheZOD1325 reproduction run, LACS off: `trizod_potenci_only.json`, `reproduce_summary.json`, `summary.json`, `per_entry.csv` (S24, S17, `make_numbers.py`) | `<checkout>/data/<RECORD_CHEZOD>` on the record's root, else `<root>/data/interim/chezod_verification` |
| `TRIZOD_REREF_ABLATION` | re-referencing ablation of `scripts/validation/rereferencing_ablation.py` (S6d) | `<checkout>/data/<RECORD_ABLATION>` |
| `TRIZOD_THRESHOLD_FRAMEWORK_DIR` | threshold framework run (S20; `threshold_numbers.py --framework-dir`) | `<checkout>/data/<RECORD_FRAMEWORK>`; `threshold_numbers.py` has none |
| `TRIZOD_MMSEQS` | the MMseqs2 binary (`paper_config.mmseqs_exe`) | `tools/mmseqs-18-8cc5c/mmseqs/bin/mmseqs` of the root or the checkout, else `mmseqs` on `PATH` |
| `TRIZOD_CACHE_DIR` | the caches (and `make_numbers.py --work-dir`) | `tmp/` of the code checkout |
| `TRIZOD_RAW_BMRB` | raw snapshot of Fig. 4c, S23 and `bound_numbers.py` | `<root>/data/raw/bmrb_entries_2026-11-11` if present, else `<root>/data/raw/bmrb_entries` |
| `TRIZOD_KNOWN_ISSUES` | the release's `known_issues.tsv` (`bound_numbers.py`) | the one next to a Parquet identical to the release's |

Rules that keep one build:

- The four build variables (`TRIZOD_BUILD_DIR`, `TRIZOD_RELEASE_DIR`, `TRIZOD_BUNDLE`,
  `TRIZOD_REBUILD_LOG`) go together. Setting only some of them, or another data root
  without them, stops with an error.
- `make_numbers.py` has no default build: it needs the four build variables and the data
  root (`TRIZOD_DATA_ROOT` or `--root`). `threshold_numbers.py` needs `--framework-dir` and
  `--release` (or `TRIZOD_THRESHOLD_FRAMEWORK_DIR` and `TRIZOD_RELEASE_DIR`).
- With the build variables set, S20 also needs `TRIZOD_THRESHOLD_FRAMEWORK_DIR`.
- The default build must carry the dataset version of `trizod/dataset/release_info.py`,
  or the scripts stop. After a new version, point the `RECORD_*` constants at its build or
  select it with the variables. A build selected by the variables may be an older one; it
  gets a note on stderr.
- The release label and pipeline version come from the bundle's `MANIFEST.json`
  (`style_paper.RELEASE`, `style_paper.PIPELINE`).

The build of record named by the variables, as `make_numbers.py` needs it (the build
folder's `scripts/env_2026-12-03b.sh` sets these and more):

```bash
T=/path/to/trizod                                  # the checkout holding data/
RB=$T/data/interim/rebuild-2026-12-03b
export TRIZOD_DATA_ROOT=$RB/root
export TRIZOD_BUILD_DIR=$RB/build
export TRIZOD_RELEASE_DIR=$T/data/release/trizod-dataset-v0.4.3
export TRIZOD_BUNDLE=$TRIZOD_BUILD_DIR/release_bundle/trizod-dataset-0.4.3
export TRIZOD_REBUILD_LOG=$RB/build.log
export TRIZOD_THRESHOLD_FRAMEWORK_DIR=$RB/calibration
# then the commands above, unchanged
```

## What each script makes

Script names follow an older figure numbering; the output names follow the draft.
Supplementary figures are named by their plan ID (S2, S3, ...); the draft prints them
renumbered in order of first citation (`scripts/manuscript/supp_citation_order.py`).

Outputs are relative to `--out-dir`. In the inputs, "Parquet" is the release
`trizod_dataset.parquet`, "shifts" is `trizod_shifts.parquet`, "tiers" are the bundle's
per-tier `scores/<tier>/scores.json`, and "raw scan" is the cached scan of the raw
NMR-STAR files (`paper_raw_scan.py`).

| Figure | Script | Writes | Main inputs |
|---|---|---|---|
| Fig. 1a, dataset overview | none: TikZ `fig1a_overview.tex` in the draft | | macros from `numbers.tex` |
| Fig. 1b, deposited pH and temperature | `fig2_composition.py` | `fig1b_conditions.pdf` (60 x 54 mm); `source_data/fig2a_conditions.csv` | Parquet, tiers, raw scan, `filter_defaults` |
| Fig. 1c, replicate agreement per tier | `fig3a_reliability.py` | `fig1c_replicates.pdf` (44 x 54 mm); `source_data/fig4b.csv`, `fig3_data/fig3a*` | Parquet, tiers, bundle train FASTAs |
| Fig. 1d, held-out sets vs training | `fig3c_split.py` | `fig1d_split.pdf` (54 x 54 mm); `fig5_data/fig5a_points.csv`, `fig5ab_numbers.json` | Parquet, bundle train and test FASTAs, tiers, MMseqs2 |
| scale against CheZOD1325 (Fig. 1e until 9 Dec 2026; no longer in the paper) | `fig1c_scale.py` | `fig1e_scale.pdf` (78 x 58 mm); `source_data/fig1c.csv` | Parquet, CheZOD1325 and CheZOD117 sequences, MMseqs2 |
| Fig. 2a, one chain record | `fig1b_record.py` | `fig2a_record.pdf` (112 x 57 mm); `source_data/fig1b.csv`, `fig1b_rule.csv` | Parquet, shifts, raw scan; the chain is chosen by a fixed rule (`select_example`) |
| Fig. 2b, shifts by atom type | `fig2_composition.py` | `fig2b_shifts.pdf` (45 x 57 mm); `source_data/fig2c_*.csv` | shifts |
| Fig. 2c, sample properties per tier | `fig2_composition.py` | `fig2c_properties.pdf` (80 x 45 mm); `source_data/fig2b_annotations.csv` | Parquet, tiers, raw scan |
| Fig. 2d, repeated measurements | `fig2_composition.py` | `fig2d_repeats.pdf` (78 x 45 mm); `source_data/fig2d_*.csv`, bins in `fig2_summary.json` | Parquet |
| Fig. 3a, same residue, different shift count | `fig2a_kpaired.py` | `fig3a_kpaired.pdf` (72 x 53 mm); `source_data/fig3b_kpaired.csv` (with each score's gap and the plotted percentages) | Parquet (`--replot` redraws from the CSV) |
| Fig. 3b, probability of disorder against G | `supp_s20_threshold.py` (`draw_calibration`) | `fig3b_calibration.pdf` (86 x 53 mm); data as S20 | the threshold framework run (`TRIZOD_THRESHOLD_FRAMEWORK_DIR`) |
| Fig. 3c, baselines against the replicate ceiling | `supp_s10_baselines.py` (`draw_main`) | `fig3c_baselines.pdf` (160 x 36 mm); `fig5_data/fig5c_*` | Parquet, tiers, MMseqs2; intervals resample homology components (`test_component`) |
| Fig. 4a, same vs different conditions | `fig3b_conditions.py` | `fig4a_conditions.pdf` (71 x 47 mm; two groups drawn, all three in the CSV); `source_data/fig4a.csv`, `fig3_data/fig3b*` | Parquet, tiers, raw scan |
| Fig. 4b, temperature: one single-study pair | `fig4b_pair.py` (also the profile look of Fig. 4b-d, `profile_panel`) | `fig4b_pair.pdf` (89 x 47 mm); `source_data/fig4c_profiles.csv`, `fig4c_pairs.csv` (Suppl. Table 14 data), `fig4c_numbers.json` | Parquet, unfiltered tier, raw scan |
| Fig. 4c, binding: 4E-BP1 | `fig4d_bound.py` | `fig4c_bound.pdf` (80 x 47 mm); `fig4_data/fig4d_*.csv`, `fig4d_numbers.json` (every case and the direction counts) | Parquet, shifts, raw BMRB (`TRIZOD_RAW_BMRB`), MMseqs2 |
| Fig. 4d, membrane mimetic: α-synuclein | `fig4_membrane.py` | `fig4d_membrane.pdf` (80 x 47 mm); `source_data/fig4d_membrane.csv`, `fig4_data/fig4d_membrane_numbers.json` | Parquet, tiers |
| S1, training and test sets | none: TikZ `S1.tex` in the draft | | |
| S2, G-score theory | `supp_s2_gscore_theory.py` | `S2.pdf`; `suppfigs_b_data/S2_summary.json` | Parquet, `trizod.scoring` |
| S3, filter losses per tier | `supp_s3_filter_losses.py` | `S3.pdf`; `suppfigs_a_data/S3_filter_losses.csv`, `S3_cosolvent_groups.csv` | build log, the build's pickles (`TRIZOD_PKL_DIR`; stale ones re-parsed from the raw snapshot), `filter_defaults` |
| S4, ionic strength, pressure, physical state | `supp_s4_conditions.py` | `S4.pdf`; `suppfigs_a_data/S4_*` | Parquet, tiers, raw scan, `filter_defaults` |
| S5, composition | `supp_s5_composition.py` | `S5.pdf`; `suppfigs_a_data/S5_*` | Parquet, tiers, raw scan |
| S6, re-referencing | `supp_s6_rereferencing.py` | `S6.pdf`; `suppfigs_c_data/S6*` | Parquet, shifts, unfiltered tier, `external/bmrb_lacs/`, the ablation (`TRIZOD_REREF_ABLATION`; without it panel d is left out) |
| S7, what drives the tier gain | `supp_s7_replicates.py` | `S7.pdf` (160 x 97.5 mm; a-c in one row, d below: the chart of `fig3b_conditions.draw_flags_on`, S21 until 14 Dec 2026; the other analyses in the CSVs); `suppfigs_b_data/S7_*` | Parquet, tiers |
| S8, ubiquitin and replicate gallery | `supp_s8_replicate_gallery.py` | `S8.pdf`; `suppfigs_c_data/S8_*` | Parquet, raw BMRB (ubiquitin entries), MMseqs2 |
| S10, baselines and headroom | `supp_s10_baselines.py` | `S10.pdf`; `suppfigs_b_data/S10_*` | as Fig. 3c |
| S12, failure cases | `supp_s12_failure_cases.py` | `S12.pdf`; `suppfigs_b_data/S12_*` | Parquet, shifts, tiers |
| S15, shift companion table | `supp_s15_shift_companion.py` | `S15.pdf`; `suppfigs_a_data/S15*` | shifts, Parquet, tiers |
| S16, MAD far-outlier flag | `supp_s16_mad_flag.py` | `S16.pdf`; `suppfigs_a_data/S16*` | shifts, Parquet, tiers |
| S17, CheZOD reproduction in detail | `supp_s17_chezod_reproduction.py` | `S17.pdf`; `suppfigs_b_data/S17_*` | CheZOD1325, the LACS-off run, unfiltered tier |
| S18, offsets against PANAV | `fig2b_panav.py` | `S18.pdf`; `source_data/S18_*.csv` | Parquet, shifts, `external/panav_offsets.json`, raw BMRB |
| S20, G-score cuts | `supp_s20_threshold.py` | `S20.pdf`; `suppfigs_d_data/S20*.csv` | the threshold framework run (`TRIZOD_THRESHOLD_FRAMEWORK_DIR`) |
| (S21 until 14 Dec 2026, now S7d) | `fig3b_conditions.py` | `fig4d.pdf` (100 x 47 mm, no longer in the paper); `source_data/fig4d.csv` | as Fig. 4a |
| S22, TriZOD against rBMRB | `scripts/rbmrb/fig_rbmrb_comparison.py` | `fig_rbmrb_comparison.pdf` in `$RBMRB_OUT`, not `--out-dir`; the draft holds it as `S22.pdf` | the rBMRB comparison runs (settings and run order in `scripts/rbmrb/rbmrb_common.py`) |
| S23, binding shifts G towards order; a membrane mimetic changes it more often (c, d, since 14 Dec 2026) | `supp_s23_bound_trend.py` (numbers of c, d and of the pair rules: `scripts/manuscript/s23_numbers.py`) | `S23.pdf` (160 x 116 mm); `fig4_data/S23_bins.csv`, `S23_sequences.csv`, `S23_membrane_pairs.csv` | as Fig. 4c |
| S24, CheZOD1325 reproduction | `fig2c_chezod.py` | `S24.pdf` (78 x 58 mm, no letter); `source_data/fig3c_chezod.csv` | CheZOD1325, the LACS-off run (`$TRIZOD_CHEZOD_VER/trizod_potenci_only.json`, or `--potenci-only PATH`), unfiltered tier |
| S25, disorder shares per set | `fig3c_split.py` | `S25.pdf` (78 x 58 mm, no letter); `fig5_data/fig5b_disorder_classes.csv`, `fig5ab_numbers.json` | as Fig. 1d |
| S27 (proposed ID), prothymosin α and measles NTAIL free and bound | `supp_s27_bound_profiles.py` | `S27.pdf` (160 x 47 mm); `source_data/S27_profiles.csv` | as Fig. 4c |

The draft does not place S4, S10, S17 and S18 at present; their scripts still run, and
`make_numbers.py` uses the S10 and S17 analyses.

Figure numbers follow the dataset-first layout of 8 Dec 2026. Source-data files keep the
names of the old figure numbers (for example `source_data/fig4b.csv` is Fig. 1c).
`fig2_composition.py` no longer writes the old 2 x 2 figure, `fig2_composition.pdf`
(10 Dec 2026). Outputs the draft no longer places, still written: `fig3c_chezod.pdf` (the old
Fig. 3c, 52 x 52 mm, `fig2c_chezod.py`) and `fig3a_ubiquitin.pdf` (the old Fig. 3a,
`fig1a_ubiquitin.py`, retired: Supplementary Fig. S8a shows the ubiquitin profiles;
`make_numbers.py` and S8 still use its analysis).

### Modules that are not generators

- `paper_config.py`: build selection, the G-score cuts, the release's test splits
  (`TEST_SPLITS`: `test_trizod`, `test_chezod117`, never training), input-keyed caches and
  the MMseqs2 binary. It imports neither matplotlib nor pyarrow.
- `style_paper.py`: shared style, paths, loaders and `--out-dir` handling. Artwork is drawn
  at its final size and placed at 1:1: 160 mm full width (`W_DOUBLE`), 78 mm half width
  (`W_SINGLE`). All text is 7 pt, nothing is below 6 pt, and panel letters are 8 pt bold.
  Each entity keeps one colour in every figure (`ENTITY`, `CAT`, `COND`, the tier ramp).
  Every figure names the TriZOD test set `TRIZOD_TEST` ("TriZOD397", after its size, as
  the draft's `\TriZODTest`), built from the bundle's count of test chains.
- `fig3_replicates.py`: the replicate analyses behind Figs. 1c, 3a, 4a and 4b, S7, S10 and the
  single-study pairs (`one_factor_pairs`). Run alone, it writes
  `fig3_data/one_factor_pairs.csv`.
- `release_stats.py`: repeated measurements of exact sequences (Fig. 2d) and the check
  behind the ubiquitin example of `fig1a_ubiquitin.py`.
- `paper_raw_scan.py`: the raw NMR-STAR scan (submission dates, sample conditions,
  organisms) and the "deposited condition" rule. Run it alone with `--refresh` to rebuild
  its cache.

## Caveats

- **Re-scoring.** Three steps run scoring or filtering code, each in a subprocess without
  pyarrow, and only when their cache misses or on `--recompute` / `--refresh`: S6c
  re-scores 150 sampled chains with `get_offset_corrected_shifts()`; Fig. 4c re-scores its
  case chains; S3 rebuilds the pre-filter frames from the build's pickles (about 10 min),
  re-parsing in memory those written by other parsing code from the build's raw snapshot
  (`trizod.figures.build_entries`), after checking each file against the hash its pickle
  recorded.
- **Caches.** Intermediates are cached under `tmp/` of the code checkout (or
  `$TRIZOD_CACHE_DIR`): `manuscript_numbers/`, `paper_figures/` (raw scan, deposited
  conditions, entry authors, S3 cosolvent groups), `paper_figs/` (PANAV loop map, S6c
  recovery, S8 case search, CheZOD117 components), `fig1c_mmseqs/`, `fig3c_split/` and
  `bound_numbers/` (Fig. 4c, S23, S27, `bound_numbers.py`, `s23_numbers.py`). Each cache is keyed by its inputs:
  the snapshot's `BMRB_SNAPSHOT.json`, the bundle's `MANIFEST.json` or the release
  Parquets, the code that computes it, and the MMseqs2 inputs, options and version. A cache
  written for other inputs is recomputed, never reused, so one cache folder serves every
  build. To force a recompute, pass `--refresh` (`make_numbers.py`, `bound_numbers.py`,
  `s23_numbers.py`, `fig2_composition.py`, `fig3c_split.py`, `fig4d_bound.py`, S8, S23,
  S27) or `--recompute`
  (S6), or delete the cache.
- **MMseqs2 version.** Figs. 1d, 1e, 3c and 4c, S8, S10, S23, S25, `make_numbers.py`,
  `bound_numbers.py` and `s23_numbers.py` stop unless the binary is the version the bundle's `MANIFEST.json`
  records. Versions differ on alignments near the thresholds.
- **G-score cuts.** The cuts are set in `paper_config.py` only: `G_ORD` = 0.15 (ordered
  below), `G_DIS` = 0.35 (the binary cut) and `G_CONF` = 0.70 (confidently disordered
  from). A residue is disordered at G >= cut. `style_paper` re-exports them, and both
  numbers scripts import them. `threshold_numbers.py` and `supp_s20_threshold.py` stop when
  the framework run used other values, so a recalibration changes that one place.
- **Float32 columns.** G-scores up to v0.4.2, pH, temperature and offsets are float32 in
  the release. Read them through `style_paper.widen` / `style_paper.arr`, which return the
  stored decimal value: a G stored as 0.35 then passes `G >= G_DIS`, as it does in
  `scores.json`. Condition differences go through `style_paper.abs_diff` (rounded), so
  pH 6.8 and 6.6 are 0.2 apart.
- **Columns.** `style_paper.load_main` raises `KeyError` for a column the release lacks, so
  some scripts do not run on older releases. `style_paper.membrane_sample` is the one
  "membrane-mimetic sample" rule; `membrane_mimetic` names every class found, a sub-CMC
  additive included, so `membrane_mimetic.notna()` does not mean a membrane sample.
- **Snapshot date.** `make_numbers.py` reads the snapshot's retrieval date from
  `BMRB_SNAPSHOT.json` in `<root>/data/raw/bmrb_entries/` and fails without it. The file is
  written when the snapshot is downloaded.
- **CheZOD run.** `make_numbers.py` marks the CheZOD macros STABLE only when the run's
  `RUN_INFO.json` records the current `scoring_cache_version`, `bmrb_parser_version` and
  the SHA-256 of `trizod_potenci_only.json` (`potenci_only_sha256`). Otherwise they are
  PREVIEW. `scripts/validation/reproduce_chezod.py --score` writes the stamp.
- **`fig4d.pdf` is not Fig. 4d.** `fig4d.pdf` (from `fig3b_conditions.py`) is Suppl.
  Fig. S21 until 14 Dec 2026, now drawn as S7d. Main Fig. 4d is `fig4d_membrane.pdf`, from `fig4_membrane.py` (since 10 Dec 2026).

## Manuscript utilities (`scripts/manuscript/`)

These only read the draft and run with plain `python3`:

- `supp_citation_order.py --draft <draft>`: order of first citation of the supplementary
  items.
- `wordcount.py <draft> <scratch-out>`: word counts per section; needs `texcount`.
