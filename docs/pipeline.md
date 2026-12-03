# TriZOD Pipeline

Detailed walkthrough of the TriZOD data processing pipeline, from raw BMRB
NMR-STAR files to per-residue disorder scores.

## Overview

```
BMRB NMR-STAR files
    │
    ▼
1. Parse entries (bmrb.py)
    │
    ▼
2. Build peptide DataFrame
    │
    ▼
3. Pre-filter
    │
    ▼
4. Compute scores (POTENCI + scoring)
    │
    ▼
5. Post-filter
    │
    ▼
6. Output (CSV / JSON)
```

## Stage 1: Parse BMRB Entries

**Module**: `trizod/bmrb/bmrb.py`

Each BMRB NMR-STAR file is parsed into a `BmrbEntry` object containing:

- **Entity** — molecular identity: name, sequence, polymer type, fragment info
- **Assembly** — composition (number of components, organic ligands, metal
  ions), paramagnetic flag, per-entity physical state (e.g. native, denatured)
- **SampleConditions** — temperature (K), pH, ionic strength (M), pressure
- **ShiftTable(s)** — assigned chemical shifts per atom per residue

The parser extracts structured data from the NMR-STAR tag-value format, handling
missing fields, unit ambiguities (e.g. Celsius vs Kelvin), and multi-entity entries.
An entry that cannot be parsed is left out; the run lists such entries grouped by
reason (e.g. "no chemical shift data"), with their IDs.

## Stage 2: Build Peptide DataFrame

**Module**: `trizod/trizod.py` → `create_peptide_dataframe()` + `fill_row_data()`

Each BMRB entry can contain multiple shift tables, entity assemblies, and
entities (chains). The DataFrame gets one row per unique
`(shift_table, entity_assembly, entity)` combination — most entries produce a
single row, but multi-chain complexes or entries with multiple shift tables
produce several.

Columns populated at this stage:

- **IDs**: `entryID`, `stID`, `entity_assemID`, `entityID`
- **Conditions**: `temperature` (K), `pH`, `ionic_strength` (M)
- **Sequence**: `seq` (one-letter code), used later for POTENCI predictions
- **Shift statistics**: `total_bbshifts`, `bbshift_types` (how many of the 7
  atom types are present), `bbshift_positions` (residues with at least one shift)
- **Metadata**: `entity_name`, `exp_method`, `exp_method_subtype`,
  `citation_title`, `citation_DOI`
- **Flags**: `paramagnetic`, keyword booleans (`keyword:<kw>`) and
  perturbing-cosolvent booleans (`cosolvent:<token>`, e.g. `cosolvent:urea`),
  each in a column of its own (`pipeline.flag_column`), so no keyword or token
  can replace another column or filter.
- **Placeholders** (filled in Stage 4): `scores`, `k`, the 21 offset columns
  `off_<atom>_sigma` / `lacs_off_<atom>_ppm` / `total_off_<atom>_ppm` for the
  seven backbone atoms (`trizod.offsets.OFFSET_COLUMNS`),
  `total_bbshifts_post`, `bbshift_types_post`, `bbshift_positions_post`

The backbone shifts array (`seq_len x 7` float matrix + boolean mask) is not
stored in the DataFrame — it is computed on the fly during Stage 4 scoring.

Only backbone atom types defined in `BACKBONE_ATOMS` are retained. Pro-chiral
methylene/methyl protons — glycine `HA2/HA3`, non-Ala `HB2/HB3`, and Ala
`HB1/HB2/HB3` — are always collapsed into `HA`/`HB` via averaging (POTENCI only predicts
the mean value, so stereospecific vs non-stereospecific makes no difference). Non-canonical residues are dropped from the shift table entirely (they remain as `X` placeholders in the sequence and
contribute no shifts).

## Stage 3: Pre-filter

**Module**: `trizod/pipeline.py` → `prefilter_dataframe()`

Entries are filtered based on configurable criteria organized into four preset
levels (`unfiltered`, `tolerant`, `moderate`, `strict`). Each filter can be
overridden individually via CLI. See [filtering.md](filtering.md) for the
complete filter reference with default values per tier.

Rows missing any required value (`exp_method`, `temperature`,
`ionic_strength`, `pH`, `seq`, or `total_bbshifts`) are rejected; the loss
report lists them as `missing values`.

The filters cover the experiment method, the sample conditions (temperature, pH,
ionic strength, pressure), shift coverage, the sequence, the deposited physical
state, keywords, perturbing cosolvents, membrane mimetics and the paramagnetic
flag. Their rules, searched fields and per-tier values are in
[filtering.md](filtering.md) only.

Note: the `unit-assumptions`, `unit-corrections`, and `default-conditions`
settings in `filter_defaults` are **not filters** — they control how sample
condition values are parsed in Stage 2 (whether to assume SI units for missing
unit annotations, fix outlier temperatures, impute defaults for missing pH /
temperature / ionic strength). They affect which values the physicochemical
filters see, but are not filter criteria themselves.

`print_filter_losses()` reports per-filter counts: how many entries each filter
removed, and how many were *uniquely* removed (would have passed if only that
filter were disabled). The missing-value gate counts as one more filter, and a
filter that cannot judge a row (no method recorded) counts as removing it.

## Stage 4: Compute Scores

**Modules**: `trizod/pipeline.py` → `compute_scores()`, `trizod/potenci/potenci.py`,
`trizod/scoring/scoring.py`

This is the core computation, applied per row via `compute_scores_row()`
(`trizod/trizod.py`):

### Re-referencing (`--rereference-mode`)

NMR chemical shifts can carry systematic **referencing errors** (a constant
per-atom offset from a mis-set spectral reference). TriZOD corrects these before
scoring; the strategy is chosen with `--rereference-mode`:

- **`none`** — raw shifts, no correction.
- **`lacs`** — LACS pre-correction only (`trizod/lacs/lacs.py`). LACS detects
  offsets by regressing observed secondary shifts against the **Wishart (1995)
  random-coil** reference, independent of POTENCI, and works on structured and
  disordered residues alike. It is applied to the observed backbone shifts
  **before** the POTENCI comparison below.
- **`potenci-only`** — the POTENCI/AIC offset correction of §4c only (this is the
  CheZOD-equivalent method; see [lacs.md](lacs.md) and the CheZOD reproduction).
- **`both`** (default) — LACS pre-correction, then the POTENCI/AIC offset
  correction of §4c on the residual. LACS handles the bulk referencing error;
  the POTENCI/AIC step mops up residual per-atom biases POTENCI still sees.

LACS offsets are applied as fitted for C, CA, CB, HA, N and HN, with no size
limit; HB gets none. Applying small N and HN offsets is deliberate: the POTENCI
residual-offset step follows anyway, and leaving them unapplied moved borderline
chains across the strict offset limit (see [lacs.md](lacs.md#what-the-pipeline-applies)).

`--no-offset-correction` scores the shifts as deposited, the same as
`--rereference-mode none`. With `--rereference-mode lacs` it keeps the LACS step;
with `both` or `potenci-only` it is refused as a contradiction.

See [lacs.md](lacs.md) for the LACS algorithm and its differences from the
original MATLAB implementation.

### 4a. POTENCI Random Coil Prediction

`potenci.get_pred_shifts()` predicts what chemical shifts would be expected for a
disordered (random coil) version of the sequence, given the sample conditions
(temperature, pH, ionic strength). This accounts for:

- Sequence-dependent neighbor effects (5-residue sliding window)
- Temperature corrections
- pH-dependent titration of ionizable residues (D, E, H, C, K, R, Y), skipped at
  exactly pH 7.0 (see [potenci.md](potenci.md))
- Ionic strength via Debye-Hückel electrostatics

POTENCI dominates pipeline runtime (~92%), primarily due to iterative pKa fitting
with `scipy.optimize.curve_fit`.

### 4b. Secondary Chemical Shifts and Weighting

For each residue and atom type, the secondary chemical shift (SCS) is:

```
SCS = observed_shift - predicted_shift
```

The result is a `(seq_len, 7)` array of differences — one column per backbone
atom type. Each SCS is then divided by its atom-type-specific weight from
`REFINED_WEIGHTS` in `trizod/constants.py`, the constants of the CheZOD program
([chezod1_1.py](https://github.com/protein-nmr/CheZOD/blob/master/chezod1_1.py)),
which gives their values but not their origin. The weights act as expected standard
deviations, normalising each atom type so they contribute proportionally
(e.g. N shifts vary over ~20 ppm while H shifts vary over ~3 ppm — without
normalisation, N would dominate). The output is still a 2D array, not a single
value per residue.

A deposited shift that POTENCI does not predict (Pro H, Gly CB and HB) is compared
with nothing and counts nowhere, as in the CheZOD program.

### 4c. POTENCI/AIC Offset Correction

`scoring.get_offset_corrected_shifts()` detects and corrects systematic biases
between observed and POTENCI-predicted shifts. This addresses referencing
errors or consistent prediction biases for individual atom types. Under the
default `--rereference-mode both`, it operates on the LACS-precorrected shifts
and so captures only the residual offset; under `potenci-only` it is the sole
correction.

The procedure:

1. **Initial Z-scores**, per residue and per triplet, are computed from the raw
   weighted SCS (no offset).
2. **Outlier detection** (`get_outlier_mask()`): a residue is left out of the offset
   estimate if its own Z exceeds 6, or if its triplet Z exceeds 6 and its own Z is
   above 0; a single shift is left out if its weighted SCS exceeds 6.
3. **Global offset** (`compute_offsets()`): per atom type, the mean weighted SCS
   over the shifts not left out. It is accepted if at least 4 shifts remain and
   `ln(sd₀/sd) × n − 1` is at least 6 (`sd₀` without, `sd` with the offset; the code
   calls this `delta_AIC`). Otherwise the offset is 0.
4. **Running offset** (`compute_running_offsets()`): the mean over a window of 9
   consecutive detected shifts per atom type, at the one position with the lowest
   mean standard deviation across atom types, subject to the same test (> 6, n = 9).
   It is never applied. It only gives a second view of which shifts are outliers:
   if the mean triplet Z with the running offset is not above the mean triplet Z
   **with no offset**, the outliers of step 2 are determined again with the running
   offset subtracted, and the global offset of step 3 is recomputed over the shifts
   that remain, from the SCS without the running offset.
5. The final weighted SCS use the global offset of step 3 (or its recomputation in
   step 4), so a published offset is always a global mean or 0.

The steps and thresholds follow the CheZOD program; the thresholds in Nielsen & Mulder
(2016) differ.

The result is recorded in three columns per backbone atom, in **two different
units** (`trizod/offsets.py`):

| column | unit | what it is |
|---|---|---|
| `off_<atom>_sigma` | multiples of `REFINED_WEIGHTS[atom]` | what `compute_offsets()` returns — the mean of `(observed − POTENCI) / REFINED_WEIGHTS[atom]`. `--max-offset` is compared against **this** |
| `lacs_off_<atom>_ppm` | ppm | the LACS offset applied, as fitted (no size limit, N and HN included), subtracted straight off the raw shift array; 0 where LACS fitted none, always 0 for HB |
| `total_off_<atom>_ppm` | ppm | `lacs_off_<atom>_ppm + off_<atom>_sigma × REFINED_WEIGHTS[atom]` — the one number to subtract from a deposited shift to reproduce the shift TriZOD scored |

Adding the first two together is a unit error of tens of ppm (the release
metadata `offset_columns` states the largest); that is what
the third column exists to prevent. The conversion is written down once, in
`trizod.offsets.total_offset_ppm()`.

`bbshift_atoms` (the backbone atom types the scorer kept a value of) and
`lacs_fitted_atoms` (those LACS fitted an offset for) say which of these offsets
are estimates; the offset of any other atom is 0.0 by default, and the shift
table publishes no corrected value for it.

### 4d. Z-score and G-score

Both scores are computed over a **3-residue window** (`convert_to_triplet_data()`):
the weighted, offset-corrected SCS of residues i-1, i and i+1, each capped at 4 in size. The
number of shifts in that window is `k`.

The CheZOD **Z-score** is a normal deviate. The sum of squares (RSS) of the `k` values
is compared with the chi-squared distribution with `k` degrees of freedom through the
transform of Canal (2005), a combination of the sixth, third and square roots of
`RSS/k` (`chi2_cdf_approx()`, which despite its name returns no CDF value). Higher
Z-scores indicate more ordered (structured) residues; lower scores indicate disorder.

The TriZOD **G-score** is a separate scoring function, not a normalisation of the
Z-score. It is the geometric mean, over the same `k` values, of the Gaussian density
at half the weighted SCS relative to its peak, rescaled to [0, 1]:

```
G = (exp(-RSS / 8k) - exp(-2)) / (1 - exp(-2))
```

1 means random coil, 0 means every shift deviates by at least 4 weights. The mean of
G under random coil hardly depends on `k` (0.88 at k = 1, 0.86 at k = 21), but its
spread does (standard deviation 0.15 and 0.04 for independent standard-normal
values), so scores with few shifts are noisier.

A residue without shifts of its own is scored from its neighbours', if they have any.
Residues before the first or after the last compared shift receive `NaN`, which always
includes the two terminal residues (POTENCI predicts none).

### Caches (`--cache-dir`, default `./tmp`)

Three caches make a re-run fast. Each key holds everything its content depends on,
so a stale entry is a miss, never a wrong hit:

| cache | key |
|---|---|
| `bmrb_entries/<id>.pkl` | the parsed entry, stamped with `bmrb_parser_version()` (the parser and `trizod/constants.py`, which it reads at parse time) and the SHA-256 of its `.str` file; another parser or another file contents is a miss |
| `potenci/<hash>.json` | sequence, temperature, pH, ionic strength, the pH-correction flag (`ph_corr`) and `potenci_cache_version()` (POTENCI code and coefficient tables) |
| `wSCS/<chain>_<mode>_v<scoring>_p<parser>_i<inputs>.npz` | chain IDs, re-referencing mode, `scoring_cache_version()` (LACS, scoring, POTENCI code and tables, constants), the parser version, and a digest of the file contents, sequence and conditions (which the unit and default options change) |

The versions are digests of the source files (`trizod/provenance.py`), so any edit to
the code or tables starts a new cache.

## Stage 5: Post-filter

**Module**: `trizod/pipeline.py` → `postfilter_dataframe()`

After scoring, a row is rejected if:

- An offset exceeds `--max-offset` (indicating unreliable data). The comparison is
  against `off_<atom>_sigma`, in sigma units — never ppm. With
  `--reject-shift-type-only`, only that atom type is dropped and the rest is scored
- The shifts left after scoring no longer meet the minimum shift types, positions
  or fraction, or a score could not be computed

## Stage 6: Output

**Module**: `trizod/trizod.py` → `output_dataset()`

Only rows that pass all filters are written, as CSV (the default: one line per
residue with `k`, Z-score and G-score) or with `--output-format json` as one JSON
record per row: sequence, sample conditions, metadata, the per-residue scores,
the offsets applied, and which atoms were kept (`bbshift_atoms`) and LACS-fitted
(`lacs_fitted_atoms`). The dataset build reads the JSON.
