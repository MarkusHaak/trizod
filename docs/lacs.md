# LACS: Linear Analysis of Chemical Shifts

`trizod/lacs/` is a Python port of BMRB's [LACS](https://github.com/bmrb-io/LACS) MATLAB program (Wang et al. 2005; Wang & Markley 2009), which detects and measures chemical shift referencing errors. It follows `ord.m` (13C and Hα) and `ordN.m` (15N and HN) step by step, with MATLAB's `robustfit` and `mahal`. It departs from them in three points: the pH < 4 table, a post-fit constant and the points of the constrained 15N/HN refit. All three are listed, with reasons, under [Differences from the MATLAB program](#differences-from-the-matlab-program).

Dataset releases up to v0.4.2 used an earlier reimplementation that departed from the MATLAB program in more ways; their LACS offsets differ, mostly in N.

## The problem

Every NMR chemical shift is measured against a reference standard. For proteins in water that standard is DSS: 1H directly, 13C and 15N indirectly through fixed frequency ratios (Markley et al. 1998). If the reference is set wrong, **every shift of that nucleus type is off by the same constant**: with the 13C reference 2 ppm too high, every CA, CB and C' shift of the entry is 2 ppm too high. RefDB (Zhang et al. 2003) found that nearly 25% of the BMRB entries with 13C assignments needed re-referencing. Wang & Markley (2009) found 15N off by more than 0.7 ppm in nearly 35% of BMRB entries, and HN off by more than 0.12 ppm in over 25%.

## The idea

The **difference** between two shifts of the same nucleus type does not depend on the reference, because the constant cancels:

```
(CA_obs - CB_obs) = (CA_true + k) - (CB_true + k) = CA_true - CB_true
```

LACS uses `(CA - CB)_secondary` as a **reference-independent X-axis**. The secondary shift of a single atom (Y-axis) keeps the offset. A non-zero Y-intercept of the X-Y regression is the referencing error.

## 13C and Hα: CA, CB, C', HA (`ord.m`)

**Step 1: pre-proline correction.** Proline perturbs the shifts of the residue before it. A residue directly followed by a proline (consecutive residue numbers) gets an amino-acid-specific correction added to CA, CB and the target shift (`_PRE_PRO`, the `procorr` table of `ord.m`). A missing shift stays missing.

**Step 2: points and input checks.** For each residue `i` of type `aa`:

```
X_i = CA_obs,i - CB_obs,i - CA_rc,aa + CB_rc,aa      (reference-independent)
Y_i = target_obs,i - target_rc,aa                    (carries the offset)
```

The random-coil values (`_RC_SHIFTS`) are the pH ≥ 4 set of Wishart et al. (1995), as in `ord.m`. X is computed in `ord.m`'s order of operations, so a point at a boundary falls on the same side as in MATLAB.

- Residues that are not one of the 20 standard amino acids are skipped (`ord.m` cannot take them); they count nowhere below.
- More than 20 residues must have CA, CB and the target shift. Cys, Gly and Pro count here.
- Cys, Gly and Pro are then dropped (Cys varies with its oxidation state, Gly has no CB, Pro has an unusual backbone). At least 20 residues must remain.
- Points with |X| > 10 ppm are dropped; this removes folded or mis-assigned CA/CB peaks. No count is checked after this filter.

**Step 3: outliers are marked, not removed.** `ord.m` computes the squared Mahalanobis distance of each point (`mahal`, sample covariance), marks the points above 0.80 of the largest as outliers in its output, and fits all points. The port does the same: the mark is kept in `LacsFit.outlier` and has no effect on the offset.

**Step 4: two robust lines.** Helix residues have large positive X, strand residues large negative X, and coil residues lie near 0. Two overlapping lines are fitted, split at an atom-specific threshold `t` (the `ths` array of `ord.m`):

| Line | Points used | Captures |
|------|------------|----------|
| Line 1 | X < +t | coil and strand |
| Line 2 | X > −t | coil and helix |

| Atom | t | Why |
|------|---|-----|
| CA, CB | 1 ppm | strong correlation with X |
| HA, C' | 6 ppm | weaker correlation; more points per line |

A line is fitted only through more than 10 points (`_MIN_POINTS_PER_LINE` = 11), with the robust fit described below.

**Step 5: offset.** The offset is the mean of the intercepts of the lines that exist; without a line there is no offset. The two intercepts are not compared: a chain whose intercepts disagree still gets their mean. The offset is rounded to 0.01 ppm, halves away from zero, as MATLAB's `round`. A positive offset means the observed shifts are too high; subtract it to correct.

## 15N and HN (`ordN.m`)

The 15N and HN secondary shifts of residue `i` correlate with the CA−CB secondary shift of the **preceding** residue `i-1`.

**Points.** After the same pre-proline correction:

```
X_i = CA_obs,i-1 - CB_obs,i-1 - (CA-CB)_rc,aa(i-1)
Y_i = target_obs,i - target_rc,aa(i) - Ncorr_aa(i-1)
```

- `(CA-CB)_rc` is `ordN.m`'s own random-coil column (`_RC_CACB`), not CA minus CB of the table above. The two differ by up to 0.5 ppm (Ala 33.6 against 33.4, Trp 27.4 against 27.9).
- `Ncorr` (`_NCORR`) is `ordN.m`'s preceding-residue correction, with its fixed subtraction (`N −1.486`, `HN −0.005`).
- A pair needs consecutive residue numbers, CA and CB of `i-1`, the target shift of `i`, a residue `i` other than Pro, a residue `i-1` other than Gly and His, and |X| ≤ 10 ppm.
- More than 20 pairs are needed. No count is checked after outlier removal.

**Outliers, in two phases.**

1. Mahalanobis passes: each pass removes the points whose squared distance exceeds 0.99 of the largest, with mean and covariance recomputed from the points left. Passes repeat until more than 2% of the points are gone (for 100 pairs: three points, as a rule one per pass).
2. Low weights: the robust line is fitted; while its lowest weight is below 0.2, that point is removed and the line refitted. If fewer than three points would remain, there is no offset (MATLAB's `robustfit` would fail).

**Slope rule.** The expected slopes are −0.4 (N) and −0.07 (HN). The line is constrained if its slope is off by more than 0.1 (N) or 0.02 (HN), **and** fewer than 66 points remain or fewer than 15% of them lie on either side (X < −2 or X > 2). It is then refitted by least squares with the slope held in [−0.45, −0.35] (N) or [−0.08, −0.06] (HN) and the intercept in [−10, 10] ppm: `ordN.m`'s `lsqcurvefit`, solved exactly. Both the decision and the refit use the points left after both outlier phases (`_fit_ordn_line`). Because of the intercept bound, a constrained N or HN offset is never larger than 10 ppm.

**Offset.** The intercept of the final line, rounded as for 13C. `ordN.m` adds a fixed +0.465 ppm (N) and +0.049 ppm (HN) after the fit; TriZOD does not.

## Robust regression (`_robustfit`)

MATLAB's `robustfit(x, y)` with its default bisquare weights, as its `statrobustfit` computes it:

1. Start from ordinary least squares.
2. Leverage `h` from the unweighted design matrix, at most 0.9999, computed once.
3. In each iteration: residuals `r` of the current fit, adjusted `r_adj = r / sqrt(1 - h)`.
4. Scale `s` = median of `|r_adj|` without its smallest value (rank − 1 values), divided by 0.6745; at least `1e-6 · std(y)`.
5. Bisquare weights `w = (1 - u²)²` for `|u| < 1`, else 0, with `u = r_adj / (4.685 s)`.
6. Weighted least-squares refit; stop once no coefficient moves by more than `sqrt(eps)` relative to its size, or after 50 iterations (MATLAB's `iterlim`).

It reproduces MathWorks' documented `robustfit` example (`x = 1:10`, `y = 10 − 2x + randn`, `y(10) = 0`): intercept 8.4504, slope −1.5278 (`tests/test_lacs.py::TestRobustfitMatlab`). Most fits converge within ten iterations. A few never settle; as in MATLAB, the result is then the 50th iterate (`tests/test_lacs.py::TestRobustFitIterationLimit`).

## What the pipeline applies

LACS runs inside scoring. `scoring.get_offset_corrected_shifts()` calls `scoring.apply_lacs_correction()` on the observed backbone shifts before they are compared with the POTENCI predictions. It runs with `--rereference-mode both` (the default) and `--rereference-mode lacs`, and is skipped with `potenci-only` and `none`. `--no-offset-correction` scores the shifts as deposited, unless `--rereference-mode lacs` is given. [pipeline.md](pipeline.md) describes the modes.

`compute_lacs_offsets()` returns every offset as fitted, and `apply_lacs_correction()` subtracts each one as fitted: C', CA, CB, HA, N and HN, with no size limit. The applied offset is reported in `lacs_off_<atom>_ppm`, 0 where LACS gave none. The MATLAB program reports offsets and applies none.

Small N and HN offsets are applied too. Wang & Markley (2009) re-reference only offsets above 0.7 ppm (N) and 0.12 ppm (HN); those limits decide whether to re-reference a deposition at all. In TriZOD the POTENCI residual-offset step follows anyway. Holding the smaller N and HN offsets back changed which residues that step uses for the other atoms and moved borderline chains across the strict limit of 2.0 σ: in a trial build with the limits, 6 pinned test chains left the strict pool; without them, 1.

HB gets no LACS offset: no LACS relation covers it. `compute_lacs_offsets()` returns None for HB, `lacs_off_HB_ppm` is 0 for every chain, and a residual HB offset is left to the POTENCI/AIC step.

The pH ≥ 4 random-coil table is used at every pH (see below).

## Differences from the MATLAB program

The offsets differ from MATLAB's in three points:

| Aspect | MATLAB (`ord.m`, `ordN.m`) | TriZOD | Why |
|--------|---------------------------|--------|-----|
| pH < 4 | a second random-coil set | the pH ≥ 4 set at every pH | see below |
| Constrained N/HN refit | on `X, Y` copied at the start of the last Mahalanobis pass: the points that pass removed and the low-weight points are back in | on the points left after both outlier phases | With fewer than 50 pairs the first removal ends the passes, so `ordN.m`'s copy holds every point and the bounded refit has no outlier protection. In a build that followed `ordN.m`, one wrong Gly N shift gave the free NTAIL chain 6566_1_1_1 an N offset of 1.32 ppm instead of 0.47 ppm, and one point 116 ppm off the line gave 18132_1_1_1 −2.14 instead of +0.57 ppm; 532 of 5,220 constrained N fits differed by at least 0.3 ppm. On BMRB's 2m07 reference the N line moves by 0.066 ppm. |
| Post-fit constant, N/HN | +0.465 / +0.049 ppm added | none (issue #20) | It appears in no LACS publication; Wang & Markley (2009) define the offset as the negative intercept. On 2,000 BMRB entries the aligned N offset against PANAV was −0.489 ppm with the constant and −0.024 ppm without it. PANAV gives no HN reference, so HN follows N by analogy. |

The rest is convention or error handling, not a different result:

- Sign: MATLAB prints −intercept (add it to correct); TriZOD keeps +intercept (subtract it to correct), its convention for all offsets.
- Where MATLAB stops with an error, the port goes on or gives no offset: it skips a non-standard residue in the 13C/Hα input, skips a Mahalanobis pass whose covariance is singular, and gives no 15N/HN offset when fewer than three points would be left.
- MATLAB applies no offset. The scorer subtracts every fitted offset (see [What the pipeline applies](#what-the-pipeline-applies)).

**Why not the pH < 4 table.** `ord.m` and `ordN.m` switch to a second random-coil set below pH 4. On the v0.4.2 chains below pH 4 it would lower the offsets by a median of 0.54 ppm (C'), 0.20 (N), 0.12 (HN), 0.08 (HA) and 0.08 ppm (CA, CB). POTENCI, which models the pH dependence of random-coil shifts, argues against the switch. If the pH ≥ 4 set over-subtracted C' by 0.54 ppm at low pH, the remaining C' deviation from POTENCI at pH < 4 should lie about 0.5 ppm lower than at pH ≥ 4. It lies higher (+0.46 ppm in 127 chains against +0.30 ppm in 7,940), and HN (+0.04 against +0.02) and HA (+0.02 against 0.00) show no shift either; N is mixed. POTENCI is itself a model and the low-pH group is small, so this weakens the case for the pH < 4 set without disproving it. Any change should first be checked against an external reference such as PANAV. In v0.4.2, 1,031 chains have pH < 4 and 192 of them carry a LACS offset (51 train, 44 redundant, 97 excluded, no test chain).

## Validation

- **BMRB's own test case.** `tests/reference/lacs/2m07_1_A.lacs_in` and `.lacs_out` ship with the MATLAB source. The port reproduces every point and every outlier mark, the CA, CB, C' and HN lines and the CA, CB and C' offsets, and, with MATLAB's fixed constant added, the printed HN offset. Refitted on `ordN.m`'s points, it also reproduces the N line and, with the constant, the printed N offset; its own N line, refitted on the points it keeps, lies 0.066 ppm higher (`tests/test_lacs.py::TestMatlabReference`).
- **An independent line-by-line translation of `ord.m` and `ordN.m`** (it reproduces the 2m07 offsets). With the pH ≥ 4 table and without the constant, the port gave its offset, or its lack of one, for every atom of 3,042 chains (3,000 random entries of the 2026-11-11 snapshot and five chosen ones): CA, CB, C', HA, HN and N, no difference. This check predates the refit on the points kept, the one change to the port since, which moves only constrained N and HN fits.
- **BMRB's LACS reports** (6,774 entries, 13C and HA only; `scripts/compare_lacs_bmrb.py`). Refitted from the points printed in each report, the port gives BMRB's offset exactly in every report without a point printed at exactly ±t (5,261 CA/CB, 4,881 HA, 4,747 C'). The reports that differ by more than 0.01 ppm (571 CA/CB, 58 C', 2 HA) all have such a point, which may have lain on either side of the split in MATLAB (its X carried floating-point noise or more digits than the print), and match when it is moved to the other side. Run on TriZOD's own parsing of the 2026-11-11 snapshot (single-chain entries), the port agrees with BMRB as below; where the input matches BMRB's to the printed 0.01 ppm and no point lies at ±t, it agrees to 0.01 ppm in every entry (73 CA, 94 HA, 112 C').

| Atom | Entries | Median \|Δ\| (ppm) | Within 0.1 ppm | Within 0.3 ppm |
|------|--------:|-----------------:|-----------------:|-----------------:|
| CA, CB | 6,482 | 0.02 | 94.0% | 99.8% |
| HA | 5,120 | 0.01 | 100% | 100% |
| C' | 4,986 | 0.02 | 91.8% | 99.8% |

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

**Sign convention:** a positive offset means the observed shifts are too high by that amount; subtract it to correct. This matches TriZOD's offset correction in `scoring.py`.

**Requirements:** CA and CB (every regressor needs them); the counts of Step 2 and of the 15N section; for 13C and HA, at least one line with more than 10 points.

`trizod.lacs.lacs._fit_13c()` and `_fit_n()` return a `LacsFit` with the points, outlier marks, lines and offset of one fit, as `LACS.m` prints them.

## Limitations

- **Needs secondary shift spread.** LACS uses the spread between helix, strand and coil residues. Intrinsically disordered proteins have little X spread, so the regression is poorly determined.
- **CA and CB offsets are coupled.** Both use the same X-axis and both are 13C nuclei, so they get (near-)identical offsets. That is right for referencing errors, which affect all 13C equally, but LACS cannot detect an error of CA alone or CB alone.
- **Assumes a constant offset** per nucleus type. Position-dependent errors are not detected.

## References

- Wang L, Eghbalnia H, Bahrami A, Markley JL (2005) "Linear analysis of carbon-13 chemical shift differences and its application to the detection and correction of errors in referencing and spin system identifications." *J Biomol NMR* 32:13-22. [doi:10.1007/s10858-005-1717-0](https://doi.org/10.1007/s10858-005-1717-0)
- Wang L, Markley JL (2009) "Empirical correlation between protein backbone 15N and 13C secondary chemical shifts and its application to nitrogen chemical shift re-referencing." *J Biomol NMR* 44:95-99. [doi:10.1007/s10858-009-9324-0](https://doi.org/10.1007/s10858-009-9324-0)
- Markley JL, Bax A, Arata Y, Hilbers CW, Kaptein R, Sykes BD, Wright PE, Wüthrich K (1998) "Recommendations for the presentation of NMR structures of proteins and nucleic acids." *Pure Appl Chem* 70:117-142. [doi:10.1351/pac199870010117](https://doi.org/10.1351/pac199870010117)
- Zhang H, Neal S, Wishart DS (2003) "RefDB: a database of uniformly referenced protein chemical shifts." *J Biomol NMR* 25:173-195. [doi:10.1023/a:1022836027055](https://doi.org/10.1023/a:1022836027055)
- Wishart DS, Bigam CG, Holm A, Hodges RS, Sykes BD (1995) "1H, 13C and 15N random coil NMR chemical shifts of the common amino acids." *J Biomol NMR* 5:67-81.
- MathWorks, `robustfit` and `mahal` documentation (Statistics and Machine Learning Toolbox).
