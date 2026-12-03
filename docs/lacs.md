# LACS — Linear Analysis of Chemical Shifts

A Python port of the BMRB's [LACS](https://github.com/bmrb-io/LACS) MATLAB program (Wang et al. 2005; Wang & Markley 2009), which detects and measures chemical shift referencing errors. Located in `trizod/lacs/`. It follows `ord.m` (13C and Hα) and `ordN.m` (15N and HN) step by step, with MATLAB's `robustfit` and `mahal`. It departs from them in three points: the pH < 4 table, a post-fit constant and the points of the constrained 15N/HN refit; all are listed, with reasons, under [Differences from the MATLAB program](#differences-from-the-matlab-program).

The port is used from dataset v0.4.3 on. The reimplementation used up to v0.4.2 differed in more ways, one of them a bug; see [Up to v0.4.2](#up-to-v042).

## The problem

Every NMR chemical shift is measured relative to a reference standard. For proteins in water that standard is DSS: 1H directly, 13C and 15N indirectly through fixed frequency ratios (Markley et al. 1998). If the experimenter's reference is wrong, **every shift of that nucleus type is offset by the same constant amount**. For example, if the 13C reference is off by +2 ppm, then every CA, CB, and C' shift in the entry is 2 ppm too high. RefDB (Zhang et al. 2003) found that nearly 25% of the BMRB entries with 13C assignments needed re-referencing. Wang & Markley (2009) found 15N off by more than 0.7 ppm in nearly 35% of BMRB entries, and HN off by more than 0.12 ppm in over 25%.

## The core insight

The **difference** between two shifts of the same nucleus type is immune to referencing errors because the constant offset cancels:

```
(CA_obs - CB_obs) = (CA_true + k) - (CB_true + k) = CA_true - CB_true
```

LACS uses `(CA - CB)_secondary` as a **reference-independent X-axis**. The secondary shift of any single atom (Y-axis) keeps the offset. A non-zero Y-intercept of the X-Y regression reveals the referencing error.

## 13C and Hα: CA, CB, C', HA (`ord.m`)

### Step 1: Pre-proline correction

Proline perturbs the shifts of the **preceding** residue. Residues directly followed by a proline (consecutive residue numbers) get an amino-acid-specific correction added to CA, CB and the target shift (`_PRE_PRO`, the `procorr` table of `ord.m`). A missing shift stays missing.

### Step 2: Points and input checks

For each residue `i` of type `aa`:

```
X_i = CA_obs,i - CB_obs,i - CA_rc,aa + CB_rc,aa      (reference-independent)
Y_i = target_obs,i - target_rc,aa                    (carries the offset)
```

The random-coil values (`_RC_SHIFTS`) are the pH ≥ 4 set of Wishart et al. (1995), as in `ord.m`. X is evaluated in `ord.m`'s order of operations.

- More than 20 residues must have CA, CB and the target shift. Cys, Gly and Pro count here.
- Cys, Gly and Pro are then dropped (Cys varies with its oxidation state, Gly has no CB, Pro has an unusual backbone). At least 20 residues must remain.
- Points with |X| > 10 ppm are dropped. No count is checked after this filter.
- Residues that are not one of the 20 standard amino acids are skipped (`ord.m` cannot take them).

The |X| filter removes folded or mis-assigned CA/CB peaks. Up to v0.4.2, when TriZOD had no such filter for 13C, it gave the training chains 5179_1_1_1 and 18951_1_1_1 CA offsets of +24.46 and −23.83 ppm, and the excluded 15873/15874 −17.53 ppm. Almost all their points lie beyond |X| = 10 ppm (5179: 4 of 60 left), so none of them gets a 13C or Hα offset now.

### Step 3: Outliers are marked, not removed

`ord.m` computes the squared Mahalanobis distance of each point (`mahal`, sample covariance) and marks the points above 0.80 of the largest as outliers in its output. It fits all points. The port does the same: the mark is kept in `LacsFit.outlier` for checks and has no effect on the offset.

### Step 4: Two robust lines

Helix residues have large positive X, strand residues large negative X, coil residues lie near 0. Two overlapping lines are fitted, split at an atom-specific threshold `t` (the `ths` array of `ord.m`):

| Line | Points used | Captures |
|------|------------|----------|
| Line 1 | X < +t | coil and strand |
| Line 2 | X > −t | coil and helix |

| Atom | t | Why |
|------|---|-----|
| CA, CB | 1 ppm | strong correlation with X |
| HA, C' | 6 ppm | weaker correlation; more points per line |

A line is fitted only through more than 10 points (`_MIN_POINTS_PER_LINE` = 11), with the robust fit described below.

### Step 5: Offset

The offset is the mean of the intercepts of the lines that exist. Without a line there is no offset. It is rounded to 0.01 ppm, halves away from zero, as MATLAB's `round`. A positive offset means the observed shifts are too high; subtract it to correct.

The two intercepts are not compared: a chain whose intercepts disagree still gets their mean.

## 15N and HN (`ordN.m`)

The 15N and HN secondary shifts of residue `i` correlate with the CA−CB secondary shift of the **preceding** residue `i-1`.

**Points.**

```
X_i = CA_obs,i-1 - CB_obs,i-1 - (CA-CB)_rc,aa(i-1)
Y_i = target_obs,i - target_rc,aa(i) - Ncorr_aa(i-1)
```

- `(CA-CB)_rc` is `ordN.m`'s own random-coil column (`_RC_CACB`), not CA minus CB of the table above. The two differ by up to 0.5 ppm (Ala 33.6 against 33.4, Trp 27.4 against 27.9).
- `Ncorr` (`_NCORR`) is `ordN.m`'s preceding-residue correction with its fixed subtraction (`N −1.486`, `HN −0.005`). A hand-entered table once diverged from `ordN.m` and left a composition-dependent bias in N (issue #17).
- A pair needs consecutive residue numbers, CA and CB of `i-1`, the target shift of `i`, a residue `i` other than Pro and a residue `i-1` other than Gly and His, and |X| ≤ 10 ppm.
- More than 20 pairs are needed. No count is checked after outlier removal.

**Outliers, in two phases.**

1. Mahalanobis passes: each pass removes the points whose squared distance exceeds 0.99 of the largest, with mean and covariance recomputed from the points left. Passes repeat until more than 2% of the points are gone (for 100 pairs: three points, one per pass as a rule).
2. Low weights: the robust line is fitted; while its lowest weight is below 0.2, that point goes and the line is refitted. The last robust fit gives the offset, unless the slope rule below applies. If fewer than three points would remain, there is no offset (MATLAB's `robustfit` would fail).

**Slope rule.** The expected slopes are −0.4 (N) and −0.07 (HN). If the fitted slope is off by more than 0.1 (N) or 0.02 (HN), **and** fewer than 66 points remain or fewer than 15% of them lie on either side (X < −2 or X > 2), the line is refitted by least squares with the slope held in [−0.45, −0.35] (N) or [−0.08, −0.06] (HN) and the intercept in [−10, 10] ppm. This is `ordN.m`'s `lsqcurvefit`, solved exactly. Whether to constrain is decided on the points left after both phases, and the refit runs on the same points. `ordN.m` instead copies its points to `X, Y` at the start of each Mahalanobis pass and hands the copy of the last pass to `lsqcurvefit`, so the points that pass removed and the low-weight points are back in (see the differences below). The intercept bound means that a constrained N or HN offset is never larger than 10 ppm; in the v0.4.2 data three excluded chains had larger N offsets (25176_1_1_1, 25176_1_3_3 and 25442_1_2_2: −74.6, −71.9 and +300.6 ppm).

**Offset.** The intercept of the final line, rounded as for 13C. `ordN.m` adds a fixed +0.465 ppm (N) and +0.049 ppm (HN) after the fit; TriZOD does not (see the differences below).

## Robust regression (`_robustfit`)

MATLAB's `robustfit(x, y)` with its default bisquare weights, as its `statrobustfit` computes it:

1. Start from ordinary least squares.
2. Leverage `h` from the unweighted design matrix, at most 0.9999, computed once.
3. In each iteration: residuals `r` of the current fit, adjusted `r_adj = r / sqrt(1 - h)`.
4. Scale `s` = median of `|r_adj|` without its smallest value (rank − 1 values), divided by 0.6745; at least `1e-6 · std(y)`.
5. Bisquare weights `w = (1 - u²)²` for `|u| < 1`, else 0, with `u = r_adj / (4.685 s)`.
6. Weighted least-squares refit; stop once no coefficient moves by more than `sqrt(eps)` relative to its size, or after 50 iterations (MATLAB's `iterlim`).

Checked against MathWorks' documented `robustfit` example (`x = 1:10`, `y = 10 − 2x + randn`, `y(10) = 0`): intercept 8.4504, slope −1.5278 (`tests/test_lacs.py::TestRobustfitMatlab`).

Most fits converge within ten iterations. A few never settle: their iterates oscillate, and the result is the 50th, as in MATLAB. One is the CA line through X > −1 of entry 10084 (`tests/test_lacs.py::TestRobustFitIterationLimit`). Fitting the points printed in BMRB's reports, the limit of 50 reproduces every report without a point at ±t exactly; a limit of 200 missed three CA/CB reports, one C' and one HA report by 0.01 ppm. The slow fit of issue #22 (entry 10157) came from the solver used up to v0.4.2 and converges here in under ten iterations.

## What the pipeline applies

`compute_lacs_offsets()` returns every offset as fitted, and `scoring.apply_lacs_correction()` subtracts each one as fitted: C', CA, CB, HA, N and HN, with no size limit. The applied offset is reported in `lacs_off_<atom>_ppm`, 0 where LACS gave none. The MATLAB program reports offsets and applies none.

Applying small N and HN offsets is a deliberate choice, made as up to v0.4.2. Wang & Markley (2009) re-reference only offsets above 0.7 ppm (N) and 0.12 ppm (HN); those limits decide whether to re-reference a deposition at all. In TriZOD the POTENCI residual-offset step follows anyway. Leaving the smaller N and HN offsets unapplied, tried for v0.4.3, changed which residues that step uses for the other atoms and moved borderline chains across the strict limit of 2.0 σ: with the limits, 6 pinned test chains left the strict pool; without them, 1.

HB gets no LACS offset: no LACS relation covers it. `compute_lacs_offsets()` returns None for HB, `lacs_off_HB_ppm` is 0 for every chain, and a residual HB offset is left to the POTENCI/AIC step.

The pH ≥ 4 random-coil table is used at every pH (see below).

## Differences from the MATLAB program

The offsets differ from MATLAB's in three points:

| Aspect | MATLAB (`ord.m`, `ordN.m`) | TriZOD | Why |
|--------|---------------------------|--------|-----|
| pH < 4 | a second random-coil set | the pH ≥ 4 set at every pH | see below |
| Constrained N/HN refit | on `X, Y` from the start of the last Mahalanobis pass: the removed points are back in | on the points left after outlier removal | With up to 50 pairs the first removal ends the passes, so `ordN.m`'s copy holds every point and the bounded refit has no outlier protection. In the first v0.4.3 build (December 2026), which followed `ordN.m`, one wrong Gly N shift moved the free NTAIL chain 6566_1_1_1 from 0.47 to 1.32 ppm (and the POTENCI/AIC step then dropped its CA, CB and N), and one point 116 ppm off the line moved 18132_1_1_1 from +0.57 to −2.14 ppm; of 5,220 constrained N fits, 532 moved by at least 0.3 ppm. On BMRB's 2m07 reference the N line moves by 0.066 ppm. |
| Post-fit constant, N/HN | +0.465 / +0.049 ppm added | none (issue #20) | It appears in no LACS publication; Wang & Markley (2009) define the offset as the negative intercept. On 2,000 BMRB entries the aligned N offset against PANAV was −0.489 ppm with the constant and −0.024 ppm without it. PANAV gives no HN reference, so HN follows N by analogy. |

The rest is convention or error handling, not a different result:

- Sign: MATLAB prints −intercept (add it to correct); TriZOD keeps +intercept (subtract it to correct), its convention for all offsets.
- Where MATLAB stops with an error, the port goes on or gives no offset: it skips a non-standard residue in the 13C/Hα input, skips a Mahalanobis pass whose covariance is singular, and gives no 15N/HN offset when fewer than three points would be left.
- MATLAB applies no offset. The scorer subtracts every fitted offset (see [What the pipeline applies](#what-the-pipeline-applies)).

**Why not the pH < 4 table.** `ord.m` and `ordN.m` switch to a second random-coil set below pH 4. On the v0.4.2 chains below pH 4 it would lower the offsets by a median of 0.54 ppm (C'), 0.20 (N), 0.12 (HN), 0.08 (HA) and 0.08 ppm (CA, CB). POTENCI, which models the pH dependence of random-coil shifts, argues against the switch (source check of December 2026): if the pH ≥ 4 set over-subtracted C' by 0.54 ppm at low pH, the remaining C' deviation from POTENCI at pH < 4 should lie about 0.5 ppm lower than at pH ≥ 4. It lies higher (+0.46 ppm in 127 chains against +0.30 ppm in 7,940), and HN (+0.04 against +0.02) and HA (+0.02 against 0.00) show no shift either; N is mixed. POTENCI is itself a model and the low-pH group is small, so this weakens the case for the pH < 4 set without disproving it. In v0.4.2, 1,031 chains have pH < 4 and 192 of them carry a LACS offset (51 train, 44 redundant, 97 excluded, no test chain). Decide this against an external referee such as PANAV before changing it.

## Validation

- **BMRB's own test case.** `tests/reference/lacs/2m07_1_A.lacs_in` and `.lacs_out` ship with the MATLAB source. The port reproduces every point, every outlier mark, the CA, CB, C', HN and N lines and the CA, CB and C' offsets, and, with MATLAB's fixed constant added, the printed N and HN offsets (`tests/test_lacs.py::TestMatlabReference`).
- **A line-by-line translation of `ord.m` and `ordN.m`** (written for the review of December 2026, independent of the port; it reproduces the 2m07 offsets). With the pH ≥ 4 table and without the constant, the port gives its offset, or its lack of one, for every atom of 3,042 chains (3,000 random entries of the 2026-11-11 snapshot and five chosen ones): CA, CB, C', HA, HN and N, no difference.
- **BMRB's LACS reports** (6,774 entries, 13C and HA only; `scripts/compare_lacs_bmrb.py`). Fitting the points printed in each report gives BMRB's offset exactly in every report that has no point printed at exactly ±t (5,261 CA/CB, 4,881 HA, 4,747 C'). A point printed there may have lain on either side of the split in MATLAB, whose X carried floating-point noise or more digits than the print; every report that differs by more than 0.01 ppm (571 for CA and CB, 58 for C', 2 for HA) has such a point and is reproduced when the point is moved to the other side. Run on our parsing of the 2026-11-11 snapshot (single-chain entries), the port agrees with BMRB as follows; where the input is the same as BMRB's to the printed 0.01 ppm and no point lies at ±t, it agrees to 0.01 ppm in every entry (73 CA, 94 HA, 112 C'), against 60%, 88% and 43% for the code of v0.4.2.

| Atom | Entries | Median \|Δ\| port / v0.4.2 | Within 0.1 ppm port / v0.4.2 | Within 0.3 ppm port / v0.4.2 |
|------|--------:|-----------------:|-----------------:|-----------------:|
| CA, CB | 6,482 | 0.02 / 0.03 | 94.0% / 90.8% | 99.8% / 99.4% |
| HA | 5,120 | 0.01 / 0.01 | 100% / 100% | 100% / 100% |
| C' | 4,986 | 0.02 / 0.04 | 91.8% / 83.2% | 99.8% / 98.9% |

The other differences come from the input or from such tie points: BMRB ran LACS on the NMR-STAR 2.1 files, and many entries have been remediated since.

## Data tables

| Table | Source | Purpose |
|-------|--------|---------|
| `_RC_SHIFTS` | Wishart et al. 1995, pH ≥ 4, as in `ord.m` / `ordN.m` | random-coil shifts, 20 amino acids × 6 atoms |
| `_RC_CACB` | `ordN.m`, column 8 | (CA−CB) random coil of the preceding residue, N/HN |
| `_PRE_PRO` | `ord.m` / `ordN.m` `procorr` | pre-proline corrections, 20 × 6 |
| `_NCORR` | `ordN.m` `Ncorr` | preceding-residue corrections for N/HN, 20 × 2 |

## Public API

```python
from trizod.lacs import compute_lacs_offsets

offsets = compute_lacs_offsets(
    seq="MQIFVKTLTG...",           # protein sequence (1-letter codes)
    seq_nums=np.arange(1, n+1),    # residue numbers; neighbours differ by one
    obs_shifts={                    # observed shifts (NaN for missing)
        "CA": ca_array,
        "CB": cb_array,
        "C":  co_array,
        "HA": ha_array,
        "H":  h_array,
        "N":  n_array,
    },
)
# Returns: {"CA": 1.58, "CB": 1.58, "C": 1.46, "HA": -0.05, "H": 0.02, "N": -0.31, "HB": None}
#          None for atom types with too few data, and always for HB
```

**Sign convention:** positive offset = observed shifts are too high by that amount. Subtract it to correct. This matches TriZOD's offset correction in `scoring.py`.

**Requirements:** CA and CB (every regressor needs them); the counts of Steps 2 and the 15N section; for 13C and HA at least one line with more than 10 points.

`trizod.lacs.lacs._fit_13c()` and `_fit_n()` return a `LacsFit` with the points, outlier marks, lines and offset of one fit, as `LACS.m` prints them.

## Limitations

- **Requires secondary shift spread.** LACS exploits the variation between helical, strand and coil residues. Intrinsically disordered proteins have little X spread, so the regression is poorly determined.
- **CA and CB offsets are coupled.** Both use the same X-axis and both are 13C nuclei, so they give (near-)identical offsets. That is right for referencing errors, which affect all 13C equally, but LACS cannot detect an error of CA alone or CB alone.
- **Assumes a constant offset** per nucleus type. Position-dependent errors are not detected.

## Up to v0.4.2

Dataset versions up to v0.4.2 used a reimplementation that departed from `ord.m` and `ordN.m` in these ways; all published LACS offsets up to v0.4.2 were computed with it:

- 13C/Hα: Mahalanobis outliers were removed before the fit, on the unsquared distance (0.80 of the largest distance acts like 0.64 on the squared one). A 2% cap on the removed points was meant to apply but never did: the branch that should restore the least extreme outliers mixed two index orders and restored points that had not been removed.
- 13C/Hα: no |X| ≤ 10 ppm filter.
- 13C/Hα: a line needed at least 10 points; if either side had fewer, one line through all points was used.
- Counts: at least 20 residues after the filters and again after outlier removal.
- N/HN: X from CA minus CB of `_RC_SHIFTS`; one Mahalanobis pass; the low-weight loop stopped at 19 points without refitting, so the slope rule was skipped and the offset came from a fit that still held the rejected point.
- Robust fit: leverage from the weighted normal matrix, recomputed in every iteration, and the median of all absolute residuals as scale. It converged slowly; after issue #22 it allowed 200 iterations instead of 50.
- Constrained N/HN fit by grid search over the slope range; offsets rounded with Python's `round` (halves to even).

The port changes the v0.4.2 offsets as follows (17,403 chains): CA/CB change by at least 0.01 ppm in 65% of the chains that have one and by more than 0.1 ppm in 4.0%; C' in 74% and 9.3%; HA in 39% and 0.1%; HN in 88% and 0.8%; N in 97% and 37%. The N changes come from the repeated Mahalanobis passes and from `ordN.m`'s CA−CB column. (These shares are those of the first v0.4.3 build, whose bounded N/HN refit still followed `ordN.m`; the refit on the points kept changes N and HN only.) 91 chains gain a CA/CB offset and 5 lose one. In the v0.4.3 release, chains with an N offset of at least 0.5 ppm fall from 31.3% to 31.0% of all chains, and chains with an offset of at least 1 ppm in some atom from 3,058 to 2,972 (first build: 31.2% and 3,038).

## References

- Wang L, Eghbalnia H, Bahrami A, Markley JL (2005) "Linear analysis of carbon-13 chemical shift differences and its application to the detection and correction of errors in referencing and spin system identifications." *J Biomol NMR* 32:13-22. [doi:10.1007/s10858-005-1717-0](https://doi.org/10.1007/s10858-005-1717-0)
- Wang L, Markley JL (2009) "Empirical correlation between protein backbone 15N and 13C secondary chemical shifts and its application to nitrogen chemical shift re-referencing." *J Biomol NMR* 44:95-99. [doi:10.1007/s10858-009-9324-0](https://doi.org/10.1007/s10858-009-9324-0)
- Markley JL, Bax A, Arata Y, Hilbers CW, Kaptein R, Sykes BD, Wright PE, Wüthrich K (1998) "Recommendations for the presentation of NMR structures of proteins and nucleic acids." *Pure Appl Chem* 70:117-142. [doi:10.1351/pac199870010117](https://doi.org/10.1351/pac199870010117)
- Zhang H, Neal S, Wishart DS (2003) "RefDB: a database of uniformly referenced protein chemical shifts." *J Biomol NMR* 25:173-195. [doi:10.1023/a:1022836027055](https://doi.org/10.1023/a:1022836027055)
- Wishart DS, Bigam CG, Holm A, Hodges RS, Sykes BD (1995) "1H, 13C and 15N random coil NMR chemical shifts of the common amino acids." *J Biomol NMR* 5:67-81.
- MathWorks, `robustfit` and `mahal` documentation (Statistics and Machine Learning Toolbox).
