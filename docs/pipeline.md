# TriZOD scoring pipeline

How `trizod` turns BMRB NMR-STAR files into per-residue disorder scores.
`run_scoring_pipeline()` in `trizod/trizod.py` runs six stages:

| Stage | What it does | Code |
|---|---|---|
| 1. Load entries | Find and parse the BMRB files | `pipeline.find_bmrb_files()`, `pipeline.load_bmrb_entries()` |
| 2. Build the chain table | One row per chain: conditions, shift counts, flags | `create_peptide_dataframe()`, `fill_row_data()` |
| 3. Pre-filter | Apply the filters of the chosen tier | `pipeline.prefilter_dataframe()` |
| 4. Score | Re-reference, compare with POTENCI, compute Z- and G-scores | `compute_scores_row()`, `pipeline.compute_scores()` |
| 5. Post-filter | Drop chains with too large an offset or too few shifts left | `pipeline.postfilter_dataframe()` |
| 6. Output | Optional `.str` files, filter report, CSV or JSON | `print_filter_losses()`, `output_dataset()` |

`pipeline` is `trizod/pipeline.py`; the other functions are in `trizod/trizod.py`.

## Stage 1: Load the BMRB entries

`find_bmrb_files()` collects the files in `--input-dir` that match `--BMRB-file-pattern`
(default `bmr(\d+)_3\.str`). If the directory holds none, it looks in each of its
subdirectories, one level deep. Entries that BMRB no longer lists
(`trizod/dataset/data/withdrawn_entries.tsv`) are skipped.

`load_bmrb_entries()` parses each file into a `BmrbEntry` (`trizod/bmrb/bmrb.py`), or loads
it from the [cache](#caches). An entry holds:

- entities: name, sequence, paramagnetic flag;
- assemblies: composition, paramagnetic flag, the physical state of each entity;
- samples: components and solvent system;
- sample conditions: temperature, pH, ionic strength and pressure, with their units;
- shift tables: the assigned chemical shifts per residue and atom.

An entry that cannot be parsed is left out. The run lists these entries with their IDs,
grouped by reason (for example "no chemical shift data").

## Stage 2: Build the chain table

`create_peptide_dataframe()` makes one row per chain, that is, per combination of shift
table, entity assembly and entity. Most entries give one row; complexes and entries with
several shift tables give more. The chain ID is
`<entryID>_<stID>_<entity_assemID>_<entityID>`.

### Which chains are read

`BmrbEntry.get_peptide_shifts()` (`trizod/bmrb/bmrb.py`) lists the chains. Only
entities of polymer type `polypeptide(L)` give one; other entity and polymer types
(D-peptides, nucleic acids, non-polymers) are left out without a message. It skips,
with an error logged:

- a shift table whose condition list is missing, or that cites an experiment or a
  sample the entry lacks. An entry without an experiment list ignores the experiment
  citation. A table that cites no sample is kept and judged on every sample of the
  entry ([filtering.md](filtering.md#where-the-filter-looks));
- a chain whose entity assembly no assembly holds, or more than one even when the
  `Entity_ID` must match (an empty `Entity_ID` is accepted when one assembly fits);
- a chain whose entity, entity type or polymer type is missing.

In the 2026-11-11 snapshot (dataset v0.4.3) these rules skip 24 of the 18,507
L-polypeptide chains of the shift tables.

### Which columns are filled

`fill_row_data()` fills each row:

| Group | Columns |
|---|---|
| IDs | `entryID`, `stID`, `entity_assemID`, `entityID` |
| Sequence and metadata | `seq` (one-letter code), `entity_name`, `exp_method`, `exp_method_subtype`, `citation_title`, `citation_DOI` |
| Conditions | `temperature` (K), `pH`, `ionic_strength` (M), `pressure_bar`, `temperature_placeholder`, and `temperature_imputed`, `pH_imputed`, `ionic_strength_imputed` (the value is the default, not deposited) |
| Shift counts | `total_bbshifts`, `bbshift_types` (how many of the 7 atom types), `bbshift_positions` (residues with at least one shift) |
| Sample flags | `paramagnetic`, `physical_state`, `cosolvent_evidence`, `sample_state_evidence`, `membrane_mimetic`, `membrane_mimetic_sample`, and one column per keyword (`keyword:<kw>`) and per perturbing cosolvent (`cosolvent:<token>`, e.g. `cosolvent:urea`) |
| Filled in Stage 4 | `zscores` and `gscores` (as chosen with `--score-types`), `k`, the 21 offset columns (`trizod.offsets.OFFSET_COLUMNS`), `bbshift_atoms`, `lacs_fitted_atoms`, `total_bbshifts_post`, `bbshift_types_post`, `bbshift_positions_post` |

Each keyword and cosolvent has a column of its own (`pipeline.flag_column()`), so no name
can overwrite another column. The filters of Stage 3 read these columns;
[filtering.md](filtering.md) says how each flag is set.

### Which shifts are read

`bmrb.get_valid_bbshifts()` reads the seven backbone atom types of `BACKBONE_ATOMS`:
C, CA, CB, HA, H, N and HB.

- Degenerate protons are averaged into one value: Gly HA2/HA3 into HA, HB2/HB3 into HB,
  and Ala HB1/HB2/HB3 into HB. POTENCI predicts only the mean, so stereospecific
  assignments make no difference.
- Shifts on non-canonical residues are dropped. Such a residue keeps its place in the
  sequence, as `X` or as the parent letter the deposited one-letter code gives it.
- Shifts with a deposited error above 1.3 ppm are dropped, and so are shifts whose
  ambiguity code is not 1, 2 or unset.
- A chain gives no shifts at all when its table fails a check: a `Seq_ID` that is not
  an integer from 1 to the sequence length or, on a canonical residue, a `Comp_ID`
  that differs from the sequence or a value that is not a number. After the error and
  ambiguity filters, it also gives none when an HA2 or HA3 shift sits on a residue
  other than Gly or an HB1 on a residue other than Ala (no slot takes them), or when
  two rows of one atom differ in value or in deposited error; exact repeats are merged
  first. The row then has no shift count and fails the missing-value check of Stage 3.

The shift array is not kept in the table; Stage 4 reads it again.

## Stage 3: Pre-filter

`prefilter_dataframe()` applies the filters of the tier chosen with `--filter-defaults`:
`unfiltered`, `tolerant` (the default), `moderate` or `strict`. Each filter can be
overridden with its own option. The filters cover the experiment method, the sample
conditions (temperature, pH, ionic strength, pressure), shift coverage, the sequence, the
deposited physical state, keywords, perturbing cosolvents, membrane mimetics and the
paramagnetic flag. Their rules and per-tier values are in [filtering.md](filtering.md).

A row missing a required value (`exp_method`, `temperature`, `ionic_strength`, `pH`, `seq`
or `total_bbshifts`) is rejected and reported as `missing values`. A filter that cannot
judge a row (for example, no method recorded) rejects it.

Three tier settings are not filters. They decide how Stage 2 reads the sample conditions,
and so which values the filters see:

| Setting | What it does |
|---|---|
| `unit-assumptions` | Reads a temperature or ionic strength without a known unit as K or M. Off: such a value counts as missing |
| `unit-corrections` | Corrects a unit that is most likely wrong: a temperature from 1 to below 50 not marked °C or °F is read as °C, one from 50 to 100 as °F, and an ionic strength above 5 M as mM |
| `default-conditions` | Uses pH 7, 0.1 M and 298 K where a value is missing, and marks it in `pH_imputed`, `ionic_strength_imputed` or `temperature_imputed`. Off: the row is rejected |

A deposited temperature of exactly 273 K is read as a placeholder, that is, as missing
(298 K with `default-conditions`), unless the entry states 0 °C. The column
`temperature_placeholder` marks these rows; see [filtering.md](filtering.md).

## Stage 4: Score

`compute_scores_row()` scores each row that passed, through `pipeline.compute_scores()`:

1. POTENCI predicts the random-coil shifts of the sequence ([4a](#4a-random-coil-prediction-potenci)).
2. LACS removes a referencing offset per atom type from the observed shifts ([4b](#4b-lacs-offsets)).
3. The differences from the prediction are divided by per-atom weights ([4c](#4c-weighted-secondary-shifts)).
4. A residual offset per atom type is estimated against POTENCI and removed ([4d](#4d-potenciaic-offset)).
5. Z- and G-scores are computed over three-residue windows ([4e](#4e-z-score-and-g-score)).

### Re-referencing modes

A shift measured against a mis-set spectral reference carries the same offset as every
other shift of its nucleus. `--rereference-mode` decides which corrections run:

| Mode | LACS (4b) | POTENCI/AIC offset (4d) |
|---|---|---|
| `both` (default) | yes | yes, on what LACS left |
| `lacs` | yes | no |
| `potenci-only` | no | yes: the method of the CheZOD program |
| `none` | no | no: the shifts as deposited |

`--no-offset-correction` is the same as `--rereference-mode none`. With
`--rereference-mode lacs` it keeps the LACS step; with `both` or `potenci-only` it is
refused as a contradiction. `scripts/validation/reproduce_chezod.py` compares the
`potenci-only` scores with the Z-scores CheZOD published.

### 4a. Random-coil prediction (POTENCI)

`potenci.get_pred_shifts()` predicts the shifts the sequence would have as a random coil
at the sample's temperature, pH and ionic strength. The prediction includes:

- neighbour effects over a 5-residue window;
- a temperature correction;
- a pH correction for the titratable residues (D, E, H, C, K, R, Y), in which ionic
  strength enters through Debye-Hückel screening. The pH correction is skipped at
  exactly pH 7.0, which includes every imputed pH (`potenci.uses_ph_corr()`). Upstream
  POTENCI skips it from pH 6.99 to 7.01; see [potenci.md](potenci.md#the-ph-correction-at-ph-70).

POTENCI predicts nothing for the first and the last residue, for non-canonical residues,
and for Pro H, Gly CB and Gly HB. It takes most of the run time (about 92 %, mostly the
pKa fits of the pH correction). See [potenci.md](potenci.md).

### 4b. LACS offsets

`scoring.apply_lacs_correction()` runs LACS (`trizod/lacs/lacs.py`, a port of BMRB's
MATLAB program) on the observed shifts, independently of POTENCI. LACS takes secondary
shifts from the Wishart et al. (1995) random-coil table and fits the secondary shift of
each atom against the secondary (CA − CB) shift, which no referencing error affects; the
intercept is the offset. It works on structured and disordered residues alike.

The offsets fitted for C, CA, CB, HA, H and N are subtracted as fitted, with no size
limit; HB gets none. [lacs.md](lacs.md#what-the-pipeline-applies) explains why small N and
H offsets are applied too, and lists the differences from the MATLAB program.

### 4c. Weighted secondary shifts

For each residue and atom type, the secondary chemical shift (SCS) is

```
SCS = observed shift - POTENCI prediction
```

Each SCS is divided by the weight of its atom type, `REFINED_WEIGHTS` in
`trizod/constants.py`. The weights are the constants of the CheZOD program
([chezod1_1.py](https://github.com/protein-nmr/CheZOD/blob/master/chezod1_1.py)), which
gives their values but not their origin. They act as the expected spread of each atom type,
so all types contribute on the same scale: the N weight (0.4722 ppm) is seven times the
H weight (0.06708 ppm). A deposited shift that POTENCI does not predict is compared with
nothing and counts nowhere, as in the CheZOD program.

### 4d. POTENCI/AIC offset

`scoring.get_offset_corrected_shifts()` estimates a residual offset per atom type between
the observed shifts and POTENCI. Under `both` it works on the LACS-corrected shifts, so it
catches only what LACS left; under `potenci-only` it is the only correction.

1. **Initial Z-scores**, per residue and per triplet, are computed from the weighted SCS
   without an offset.
2. **Outliers** (`get_outlier_mask()`): a residue is left out of the estimate if its own Z
   exceeds 6, or if its triplet Z exceeds 6 and its own Z is above 0. A single shift is
   left out if its weighted SCS exceeds 6 in absolute value (in the repeat of step 4,
   after the running offset is subtracted).
3. **Global offset** (`compute_offsets()`): per atom type, the mean weighted SCS of the
   shifts not left out. It is accepted if at least 4 shifts remain and
   `ln(sd₀/sd) × n − 1` is at least 6 (`sd₀` without, `sd` with the offset; the code calls
   this `delta_AIC`). Otherwise the offset is 0.
4. **Running offset** (`compute_running_offsets()`): per atom type, a running mean and
   standard deviation (population) of the weighted SCS over windows of 9 consecutive
   compared shifts of that type (those POTENCI predicts). Residues without such a
   shift are skipped, so a window may span more than 9 residues, and each window is centred: its
   values belong to its fifth shift. The position used is the residue with the lowest
   mean standard deviation across atom types, among the residues on which a full window
   of every atom type observed in the chain is centred. If an observed type has fewer
   than 9 compared shifts, no residue qualifies and the step is skipped. At that
   position, the running mean of a type passes if `ln(rms/sd) × 9 − 1` exceeds 6 (`rms`
   without, `sd` with the window's mean). The running offset is never applied; it only
   gives a second view of which shifts are outliers. If a running offset passes the test
   and the mean triplet Z with it is not above the mean triplet Z without any offset,
   step 2 is repeated with the running offset subtracted, and the global offset of step 3
   is recomputed over the shifts that remain, from the SCS without the running offset.
5. The final weighted SCS use the global offset of step 3, or its recomputation in step 4.
   A published offset is therefore always a global mean or 0.

The steps and thresholds follow the CheZOD program; the thresholds in Nielsen & Mulder
(2016) differ.

Each chain gets three offset columns per backbone atom, in two different units
(`trizod/offsets.py`):

| Column | Unit | What it is |
|---|---|---|
| `off_<atom>_sigma` | multiples of `REFINED_WEIGHTS[atom]` | The POTENCI/AIC offset, as `compute_offsets()` returns it: the mean of `(observed − POTENCI) / REFINED_WEIGHTS[atom]`. `--max-offset` is compared with this column |
| `lacs_off_<atom>_ppm` | ppm | The LACS offset, as fitted and subtracted from the observed shifts; 0 where LACS fitted none, always 0 for HB |
| `total_off_<atom>_ppm` | ppm | `lacs_off_<atom>_ppm + off_<atom>_sigma × REFINED_WEIGHTS[atom]`: the one number to subtract from a deposited shift to get the shift TriZOD scored |

Never add the first two columns: that is a unit error of tens of ppm (the release metadata
`offset_columns` states the largest). The third column exists for this; the
conversion is written once, in `trizod.offsets.total_offset_ppm()`.

`bbshift_atoms` (the atom types the scorer kept a shift of) and `lacs_fitted_atoms` (those
LACS fitted an offset for) say which offsets are estimates. The offset of any other atom
type is 0.0 by default, and the release's shift table (`trizod_shifts.parquet`) gives no
corrected value for it.

### 4e. Z-score and G-score

Both scores are computed over a **3-residue window** (`convert_to_triplet_data()`): the
weighted, offset-corrected SCS of residues i−1, i and i+1, each capped at 4. The number of
shifts in the window is `k`.

The CheZOD **Z-score** is a normal deviate. The sum of squares (RSS) of the `k` values is
compared with the chi-squared distribution with `k` degrees of freedom through the
transform of Canal (2005), a combination of the sixth, third and square roots of `RSS/k`
(`chi2_cdf_approx()`, which despite its name returns no CDF value). Higher Z-scores mean
more ordered residues; lower ones mean disorder.

The TriZOD **G-score** is a separate scoring function, not a normalisation of the Z-score.
It is the geometric mean, over the same `k` values, of the Gaussian density at half the
weighted SCS relative to its peak, rescaled to [0, 1]:

```
G = (exp(-RSS / 8k) - exp(-2)) / (1 - exp(-2))
```

G = 1 means random coil; G = 0 means every shift deviates by at least 4 weights. The mean
of G under random coil hardly depends on `k` (0.88 at k = 1, 0.86 at k = 21), but its
spread does (standard deviation 0.15 and 0.04 for independent standard-normal values), so
scores from few shifts are noisier.

A residue without shifts of its own is scored from its neighbours' shifts, if they have
any. Residues before the first or after the last compared shift get `NaN`; this always
includes the first and last residue, which POTENCI does not predict.

## Stage 5: Post-filter

After the offset step, `compute_scores()` compares the absolute value of each
`off_<atom>_sigma` with `--max-offset`, in sigma units, never ppm. An offset above the
limit is set to `NaN`. `postfilter_dataframe()` then rejects a row if:

- an offset was rejected. With `--reject-shift-type-only`, only that atom type is left out
  of the scores, and the rest of the chain is scored;
- the shifts left after scoring no longer meet the minimum shift types, positions or
  fraction; or
- a score could not be computed.

The tier defaults of `--max-offset` and `--reject-shift-type-only` are in
[filtering.md](filtering.md).

## Stage 6: Output

With `--emit-str <dir>`, the run first writes one re-referenced NMR-STAR file per chain
that passed: `<dir>/bmr<entryID>_<stID>_<entity_assemID>_<entityID>_rereferenced.str`. It
holds the backbone shifts with the LACS offsets subtracted, and a `trizod_rereferencing`
saveframe with the LACS, POTENCI/AIC and total offsets, the re-referencing mode and the
pipeline version. The file uses NMR-STAR syntax with its own layout and is not a complete
NMR-STAR 3 entry; `trizod/io/str_writer.py` lists its tags.

`print_filter_losses()` then prints the filter report. For each filter it gives how many
rows the filter removed, and how many it alone removed (they would pass without that
filter); the missing-value check counts as a filter. It covers both filter stages and the
offsets rejected per atom type.

`output_dataset()` writes the rows that passed every filter:

| `--output-format` | File | Content |
|---|---|---|
| `csv` (default) | `<output-prefix>.csv` | One line per residue: the chain IDs, `entity_name`, `seq_index`, `seq`, `k` and the scores |
| `json` | `<output-prefix>.json` | JSON Lines, one record per chain: sequence, sample conditions and flags, metadata, the per-residue `k` and scores, the 21 offset columns, `bbshift_atoms` and `lacs_fitted_atoms`. The dataset build reads this format |

The scores are those of `--score-types` (default: `zscores` and `gscores`), rounded to
`--precision` decimals (default 4). `--include-shifts` adds the deposited backbone shifts,
one column per atom type; with `--no-shift-averaging`, each proton of a degenerate group
gets its own column.

## Caches

`--cache-dir` (default `./tmp`) holds three caches that make a re-run fast. Each key holds
everything its content depends on, so a stale entry is a miss, never a wrong hit:

| Cache | Key |
|---|---|
| `bmrb_entries/<id>.pkl` | The parsed entry, stamped with `bmrb_parser_version()` (the parser and `trizod/constants.py`, which it reads at parse time) and the SHA-256 of its `.str` file. Other parser code or other file contents is a miss |
| `potenci/<hash>.json` | Sequence, temperature, pH, ionic strength, the pH-correction flag and `potenci_cache_version()` (POTENCI code and coefficient tables) |
| `wSCS/<chain>_<mode>_v<scoring>_p<parser>_i<inputs>.npz` | Chain IDs, re-referencing mode, `scoring_cache_version()` (LACS, scoring, POTENCI code and tables, constants), the parser version, and a digest of the file contents, sequence and conditions (which the unit and default settings change) |

The versions are digests of the source files (`trizod/provenance.py`), so any edit to the
code or tables starts a new cache.
