# POTENCI: random-coil chemical shift prediction

POTENCI predicts the **random-coil chemical shifts** of the backbone atoms of a
protein sequence: the shifts expected if the chain had no structure at all.

TriZOD compares these predictions with the measured shifts. Large deviations
indicate structure; small deviations indicate disorder.

## Origin

TriZOD uses the POTENCI method published in:

> Nielsen JT, Mulder FAA. *POTENCI: prediction of temperature, neighbor and pH-corrected
> chemical shifts for intrinsically disordered proteins.* J Biomol NMR. 2018;70:141-165.
> [doi:10.1007/s10858-018-0166-5](https://doi.org/10.1007/s10858-018-0166-5)

The code is adapted from [protein-nmr/POTENCI](https://github.com/protein-nmr/POTENCI)
(commit `17dd2e6`, file `potenci1_3.py`), originally by Frans Mulder
(fmulder@chem.au.dk). Adapted by Markus Haak (markus.haak@tum.de) and
Tobias Senoner (tobias.senoner@tum.de).

The algorithm and the data tables are those of upstream. The code differs:

- the tables are CSV files in `trizod/potenci/data/` instead of strings in the code,
  and `float()` replaces `eval()` when they are read;
- the pKa loop is vectorised with NumPy over the pH values;
- the Debye-Hückel term is computed in log space, `exp(x² - log(e*r))`, where upstream's
  `exp(x²) / (e*r)` can overflow;
- names are snake_case (`get_pred_shifts`), constants have descriptive names
  (`DIELECTRIC_WATER`, `MIN_CHARGE_DISTANCE`), and messages go through `logging`.

## Predicted atoms

Seven backbone atom types per residue:

| Atom | Description | Notes |
|------|-------------|-------|
| `C`  | Carbonyl carbon (C') | |
| `CA` | Alpha carbon | |
| `CB` | Beta carbon | Absent for Gly |
| `N`  | Amide nitrogen | |
| `H`  | Amide proton | Absent for Pro |
| `HA` | Alpha proton | |
| `HB` | Beta proton | Absent for Gly |

The first and the last residue get no prediction, nor does a residue that is not one
of the 20 standard amino acids. The second and the second-last residue are predicted,
with a virtual terminus completing their window (see below).

## How a shift is predicted

Each predicted shift is the sum of four terms:

```
shift = center_shift + neighbour_corrections + temperature_correction + pH_correction
```

**Centre shift** (`centshifts.csv`). The random-coil shift of each amino acid and atom
type, e.g. Ala CA 52.53 ppm.

**Neighbour corrections** (`neicorrs.csv`, `termcorrs.csv`, `combdevs.csv`). The four
neighbours i-2, i-1, i+1 and i+2 shift the centre residue (`pred_pent_shift()`, on a
five-residue window). At the second and the second-last residue the missing position
is a virtual `"n"` or `"c"` residue with its own coefficients (`termcorrs.csv`).
Combination corrections (`combdevs.csv`, 247 entries) add non-additive effects: the
amino acids fall into the groups G, P, aromatic, aliphatic, positive and negative (all
others share one more group), and given pairs of centre and neighbour groups get an
extra term.

**Temperature correction** (`tempcoeffs.csv`). Linear in the temperature, with
298 K as reference:

```
correction = coeff / 1000 * (T - 298)
```

The coefficients are per amino acid and atom type. HB gets no temperature correction.

**pH correction** (`phshifts.csv`). It accounts for the protonation state of the
titratable residues D, E, H, C, K, R and Y. The N- and C-terminus titrate in the model
but change no shift. Two steps:

1. Predict the pKa of every titratable site from the sequence (`calc_pkas_from_seq()`).
   Sites interact through a Debye-Hückel model, with the distance estimated from the
   sequence separation as `d = 5.0 + sqrt(|i-j|) * 7.5` Å and screened by the ionic
   strength. Over five cycles, each site's titration curve is computed from the
   protonation states of a window of up to five sites (the others held at their
   current titration state), at 54 pH values from 1.99 to 9.94, and fitted with a
   Henderson-Hasselbalch curve for its pKa and Hill coefficient `nH`. The reference
   pKa values are in `trizod/potenci/constants.py`.
2. Correct the residue and, where `phshifts.csv` gives a value, its two direct
   neighbours (`_get_ph_corrs()`); `delta` is subtracted from the shift:

   ```
   frac     = titration_fraction(pH, predicted_pKa, nH)
   frac_ref = titration_fraction(7.0, reference_pKa, nH)
   delta    = (frac - frac_ref) * ph_shift_delta     # from phshifts.csv
   ```

### The pH correction at pH 7.0

The pipeline applies the pH correction at every pH except exactly 7.0
(`uses_ph_corr()`). This follows upstream POTENCI, whose `potenci()` switches it off
from pH 6.99 to 7.01, and is kept on purpose.

The switch makes a step at pH 7.0: the correction is not 0 there, because the predicted
pKa values differ from the reference ones. A chain at exactly pH 7.0, which includes
every imputed pH, gets no correction; a chain at pH 6.9 or 7.1 gets one. The step is
largest at His (up to about 4 sigma for His CB, about 2 sigma for its C', CA, HA and
HB, under 1 sigma at the neighbours) and averages 0.02 to 0.04 sigma over all atoms.
On the v0.4.2 chains it moves G by 0.0008 on average.

## Public API

```python
from trizod.potenci import get_pred_shifts

get_pred_shifts(seq, temperature, pH, ion, use_ph_corr=True)
```

| Parameter | Meaning |
|-----------|---------|
| `seq` | protein sequence, one-letter amino-acid codes |
| `temperature` | temperature in K (e.g. 298.0) |
| `pH` | sample pH (e.g. 7.0) |
| `ion` | ionic strength in M (e.g. 0.1) |
| `use_ph_corr` | apply the pH correction; the pipeline passes `uses_ph_corr(pH)`, False at pH 7.0 |

The result maps `(residue_number, amino_acid)` (1-based) to a dict of atom type and
predicted shift in ppm:

```python
>>> get_pred_shifts("AAGDTFKISELVK", 298.0, 7.0, 0.1, use_ph_corr=False)
{
    (2, 'A'): {'C': 178.23, 'CA': 52.71, 'CB': 19.28, 'HA': 4.32, 'H': 8.41, 'N': 123.53, 'HB': 1.39},
    (3, 'G'): {'C': 173.96, 'CA': 45.27, 'HA': 3.93, 'H': 8.29, 'N': 107.56},  # no CB, HB
    (4, 'D'): { ... },
    ...
    (12, 'V'): { ... },
    # (1, 'A') and (13, 'K') are missing: terminal residues
}
```

(Values rounded here.) The pipeline subtracts these predictions from the measured
shifts to get the secondary chemical shifts, from which it computes the Z-scores.

`getpredshifts(seq, temperature, pH, ion, usephcor=True, pkacsvfile=None,
identifier="")` keeps the upstream name and signature for PeptoneBench;
`pkacsvfile` and `identifier` are ignored.

## Cache

The data tables are read once, when the module is imported.

A prediction depends only on the sequence, the temperature, the pH, the ionic
strength, the pH-correction flag and the POTENCI code and tables. The pipeline
therefore stores each prediction on disk under `--cache-dir` (default `./tmp`), in
`trizod/cache.py`:

- **File:** `{cache_dir}/potenci/{key}.json`.
- **Key:** the first 16 characters of the SHA-256 of
  `"{seq}|{T}|{pH}|{ion}|ph_corr={0|1}|{version}"`. `ph_corr` is the `use_ph_corr`
  flag (by default `uses_ph_corr(pH)`). `version` is
  `provenance.potenci_cache_version()`, a digest of the code and data files under
  `trizod/potenci/`, so a change to the code or a table makes every cached prediction
  a miss.
- A corrupt file is ignored and the prediction computed again.
- Any `trizod` run fills the cache for the chains it scores. The cache does not depend
  on the filter settings, so a re-run with other filters mostly reads from it.

## Run time

POTENCI takes most of the scoring time, and almost all of that is the pKa fit of the
pH correction. On the 300-entry test subset a chain took about 200 ms with the pH
correction and about 1 ms without it. Sequence length and the number of titratable
residues drive the cost.

## Tests

`tests/test_potenci.py` checks the predictions against stored reference values, that
pH-sensitive residues move at non-neutral pH, that the terminal residues get no
prediction, and that Gly gets no CB or HB.
