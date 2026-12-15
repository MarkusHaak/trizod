# TriZOD filtering reference

TriZOD scores every protein chain of a BMRB snapshot and then filters the chains.
A chain here is one row of the scoring run: one shift table, entity assembly and
entity of an entry. This page lists every filter, its default in each stringency
tier, and why the rule exists.

## Stringency tiers

| tier         | what it keeps                                                                                                          |
| :----------- | :--------------------------------------------------------------------------------------------------------------------- |
| `unfiltered` | every scorable NMR chain; only minimal length and shift-coverage limits apply                                         |
| `tolerant`   | removes non-native samples (denatured, aggregated, cosolvents, high pressure, solid state, paramagnetic) and extreme conditions |
| `moderate`   | adds tighter conditions and shift coverage, unfolded and intermediate states, and membrane mimetics                   |
| `strict`     | near-physiological conditions (pH 6–8, 273–313 K, ≤ 0.5 M), all of them deposited; also drops bound states by tag and keyword |

`--filter-defaults` selects the tier; the default is `tolerant`. Every filter can
then be overridden on its own (see [Overriding a filter](#overriding-a-filter)).

The tier sizes of a release are stated in its `CHANGELOG.md`. Each scoring run
also prints what every filter removed (see
[Seeing what each filter removes](#seeing-what-each-filter-removes)).

## Defaults per tier

Source: `filter_defaults` in `trizod/trizod.py`. Ranges are inclusive.

| CLI flag                         | unfiltered  | tolerant                       | moderate              | strict                                               |
| :------------------------------- | :---------- | :----------------------------- | :-------------------- | :--------------------------------------------------- |
| `--temperature-range` (K)        | any         | 263–333                        | 273–323               | 273–313                                              |
| `--ionic-strength-range` (M)     | ≥ 0         | 0–7                            | 0–5                   | 0–0.5                                                |
| `--pH-range`                     | any         | 2–12                           | 4–10                  | 6–8                                                  |
| `--unit-assumptions`             | on          | on                             | on                    | off                                                  |
| `--unit-corrections`             | on          | on                             | off                   | off                                                  |
| `--default-conditions`           | on          | on                             | on                    | off                                                  |
| `--max-pressure-bar`             | none        | 400                            | 400                   | 400                                                  |
| `--peptide-length-range` (min)   | 5           | 5                              | 10                    | 15                                                   |
| `--min-backbone-shift-types`     | 1           | 2                              | 3                     | 4                                                    |
| `--min-backbone-shift-positions` | 3           | 3                              | 8                     | 12                                                   |
| `--min-backbone-shift-fraction`  | 0           | 0                              | 0.6                   | 0.8                                                  |
| `--max-noncanonical-fraction`    | 1           | 0.1                            | 0.025                 | 0                                                    |
| `--max-x-fraction`               | 1           | 0.2                            | 0.05                  | 0                                                    |
| `--exp-method-whitelist`         | `""`, `.`   | `""`, `solution`, `structure`  | as tolerant           | `solution`, `structure`                              |
| `--exp-method-blacklist`         | none        | `solid`                        | `solid`               | `solid`                                              |
| `--method-fallback`              | `off`       | `reject-solid`                 | `reject-solid`        | `require-solution`                                   |
| `--physical-state-blacklist`     | none        | tolerant list                  | + moderate values     | + strict values                                      |
| `--keywords-blacklist`           | none        | `denatur`                      | + `unfold`, `misfold` | + `bound`, `in complex with`, `complexed with`       |
| `--keyword-search-scope`         | `sample`    | `sample`                       | `sample`              | `sample`                                             |
| `--perturbing-cosolvents`        | none        | all tokens                     | all tokens            | all tokens                                           |
| `--exclude-membrane-mimetic`     | off         | off                            | on                    | on                                                   |
| `--exclude-paramagnetic`         | off         | on                             | on                    | on                                                   |
| `--max-offset` (σ)               | none        | 3                              | 3                     | 2                                                    |
| `--reject-shift-type-only`       | on          | on                             | off                   | off                                                  |

The physical-state lists are in [Physical state](#physical-state), the cosolvent
tokens in [Perturbing cosolvents](#perturbing-cosolvents).

At every tier a chain is also rejected when it lacks a required value: the
experimental method, temperature, ionic strength, pH, sequence or backbone-shift
count. The loss report calls this gate `missing values`.

## Overriding a filter

A flag overrides only its own filter; all other filters keep the tier's default.

```bash
# strict, but accept pH 5–9 and keep paramagnetic entries
trizod --input-dir data/raw/bmrb_entries --filter-defaults strict \
    --pH-range 5 9 --no-exclude-paramagnetic

# moderate with its own keyword list (replaces the tier's list)
trizod --filter-defaults moderate \
    --keywords-blacklist denatur --keywords-blacklist misfold

# moderate without any keyword filter
trizod --filter-defaults moderate --keywords-blacklist ""
```

- A range flag takes two values: `--pH-range 5 9`.
- `--peptide-length-range` takes a minimum; given twice, a minimum and a maximum
  (`--peptide-length-range 5 --peptide-length-range 100`).
- An on/off filter has a `--no-` form, e.g. `--no-exclude-membrane-mimetic`.
- A list flag takes one value per flag; repeat it for several values. The values
  replace the tier's list; they are not added to it.
- `""` clears a keyword, cosolvent or physical-state list. For the two method
  lists `""` is not a clear but a sentinel (see
  [Experimental method](#experimental-method)).
- A keyword or cosolvent you add is matched as a plain substring. The whole-word
  and pattern rules below apply to the built-in tokens only.

`trizod --help` lists every flag. [pipeline.md](pipeline.md) explains where the
filters sit in the pipeline.

## Sample conditions

### Temperature, pH and ionic strength

The values come from the sample condition list that the scored shift table
references. Three settings decide how they are read:

| setting              | on                                                                                                                       | off                          |
| :------------------- | :----------------------------------------------------------------------------------------------------------------------- | :--------------------------- |
| `unit-assumptions`   | a temperature or ionic strength without a known unit is read as K or M                                                  | such a value counts as missing |
| `unit-corrections`   | a temperature of 1 to < 50 without °C/°F is read as °C, 50–100 as °F; an ionic strength above 5 M is read as mM          | values are used as read      |
| `default-conditions` | a missing pH is 7, ionic strength 0.1 M, temperature 298 K, each marked in `<name>_imputed`                             | the chain is rejected        |

A recorded value that is physically impossible is invalid at every tier and never
replaced by a default: a pH outside 0.5–14, a temperature outside 250–373 K, a
negative ionic strength. A pD is converted to pD − 0.4; a pH* reading is used as
pH. The range check comes after these conversions, and for a temperature after
the °C/°F conversion and the `unit-corrections` repair. A
temperature deposited as `25` without a unit is therefore 298.15 K and valid where
`unit-corrections` is on, but 25 K and invalid at moderate, which reads it as K
(strict, without `unit-assumptions`, counts it as missing).

Two deposited values are placeholders and are read as not deposited:

- **273 K.** A temperature of exactly `273` or `273.0` (unit K or none; not 273.15)
  is treated as missing, unless the entry's own text states 0 °C ("273 K", "0 °C",
  "0 degC") in `_Entry.Details`, `_Experiment_list.Details`, `_Sample.Details` or
  the condition list's name, framecode or details. Exactly 273 K appears in 12.9 %
  of the ADIT-NMR entries submitted from July 2010 to mid-2020, against 0.6 % of
  all others, and for 237 of 247 checkable entries the co-deposited PDB entry
  gives another temperature (mostly 298 K). Strict therefore excludes these
  chains; the other tiers score them at 298 K. Column: `temperature_placeholder`.
  The rule is in `SampleConditions.get_temperature()` (`trizod/bmrb/bmrb.py`).
- **Ionic strength 0 without a unit** (`Not defined` or empty) is the deposition
  form's placeholder, not a salt-free sample.

Other ionic-strength values are used as deposited. Values deposited in mM below
1 mM are probably molar but are not repaired. The release's `known_issues.tsv`
lists the chains whose deposited ionic strength keeps them out of strict although
their sample components imply a value within the cap
(`ionic_strength_contradicts_components`).

**Strict ionic strength ≤ 0.5 M** is a convention, not a correction. POTENCI's
only ionic-strength term is a Debye–Hückel screening of the side-chain charges,
and same-sequence replicates at 0.5–5 M show no G-score difference from low-salt
ones. The cap keeps the strictest tier in the dilute-buffer regime, where that
treatment is reasonable. The tolerant 7 M cap removes nothing: after the unit
correction no value exceeds 5 M.

### Pressure

`max-pressure-bar` (400 bar from tolerant up) excludes a chain whose condition
list records a pressure at or above the limit. A pressure that is not recorded,
or has no known unit, passes as ambient.

Kilobar pressure populates partially unfolded states (Akasaka 2003; ubiquitin at
2,500 bar, bmr52344, scores G 0.68 against 0.12 at ambient), so the labels
describe a perturbed ensemble. 400 bar already moves random-coil N/HN shifts by
about 0.24–0.30 σ (Koehler et al. 2012). Deposited pressures are about 1 bar or
2,000–2,500 bar, so any cut between about 10 and 500 bar selects the same chains.

The value is converted from the deposited unit (bar, mbar, kbar, Pa, hPa, kPa,
MPa, atm, mmHg, Torr, psi; `ambient` is 1 atm) into the column `pressure_bar`.
One unit is repaired: 900–1,100 deposited as `bar` is read as hPa (bmr25704,
"1013 bar"). The release Parquet has no separate high-pressure flag; filter on
`pressure_bar >= 400`.

## Sequence and shift coverage

| filter                         | checks                                                                                             |
| :----------------------------- | :------------------------------------------------------------------------------------------------- |
| `peptide-length-range`         | sequence length; the tiers set a minimum only                                                      |
| `min-backbone-shift-types`     | number of backbone atom types with at least one shift, out of 7 (C, CA, CB, HA, H, N, HB)          |
| `min-backbone-shift-positions` | number of residues with at least one backbone shift                                                |
| `min-backbone-shift-fraction`  | those residues as a fraction of the sequence length                                                |
| `max-noncanonical-fraction`    | fraction of residues that are not one of the 20 canonical amino acids or `X` (inclusive: 1 in 40 passes 0.025) |
| `max-x-fraction`               | fraction of `X` (an unspecified canonical residue)                                                 |

The three backbone-shift minimums are checked twice: before scoring on the
deposited shifts the scorer can read, and after scoring on the shifts that were
actually scored (see [Offset rejection](#offset-rejection-and-the-post-filter)).

## Experimental method

Every tier requires `_Entry.Experimental_method` to contain `NMR`. The two lists
then match `_Entry.Experimental_method_subtype`, case ignored:

- `exp-method-whitelist` keeps a chain whose subtype matches one of the terms;
- `exp-method-blacklist` drops a chain whose subtype matches one of the terms.

The terms are joined into a regular expression, so the `.` of the unfiltered
whitelist admits any subtype. `structure` matches the PDB-style subtypes
("NMR, 1 STRUCTURE", "NMR, 20 STRUCTURES") but not `X-RAY DIFFRACTION` or
`THEORETICAL`.

`""` is a sentinel in both lists, never a search term:

- in the whitelist it admits a chain with no subtype at all;
- in the blacklist it rejects a chain with no subtype, even where the whitelist
  admits one (a `require-solution` re-admission still applies).

`--exp-method-blacklist ""` therefore does not clear the list: it replaces the
tier's list with that sentinel.

### Chains with no subtype: `method-fallback`

Many entries, mostly deposited before 2006, leave the subtype empty.
`method-fallback` decides them on what the deposition says about the sample, the
`sample_state_evidence` column (`solution`, `solid` or `unknown`). It is derived
from `_Sample.Type` of the referenced samples, `_Experiment.Sample_state` and the
experiment names.

| value              | effect                                                                                                                       |
| :----------------- | :--------------------------------------------------------------------------------------------------------------------------- |
| `off`              | the two lists alone decide                                                                                                   |
| `reject-solid`     | any chain with `solid` evidence is rejected, whatever its subtype; a chain with no subtype passes on the whitelist's `""`   |
| `require-solution` | the same veto, and a chain with no subtype is admitted only on `solution` evidence                                           |

The fallback applies only to a missing subtype, never to a present but
uninformative one. A bare `NMR` subtype is rejected from tolerant up, whatever
its sample says.

The `solid` verdict needs solid evidence (a solid sample type or state, or a
solid-state experiment such as DARR, PDSD, PISEMA, REDOR or CP-MAS) and no
solution-type experiment (NOESY, TOCSY, COSY, TROSY, HNCACB, CBCA(CO)NH, HBHA,
HCCH, …). A real solution structure with a mistyped `_Sample.Type` (BMRB 34067)
is therefore kept. HSQC/HMQC and the proton-detected hNCO/hCANH do not count as
solution evidence, because fast-MAS solid-state work runs them too. Bicelles,
micelles and liquid crystals count as solution.

## Physical state

`physical-state-blacklist` reads `_Entity_assembly.Physical_state` of the
chain's own entity assembly. It matches exactly (case ignored, whitespace
stripped), never as a substring: `partially denatured` and `not denatured` are
both deposited values.

| tier     | denied values                                                                                                                                                              |
| :------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| tolerant | `misfolded`, `non-native`, `aggregated`, `amyloid`, `amyloid fibril(s)`, `fibril(s)`, `fibrillar`, `molten globule`; `denatured`, `partially denatured` if corroborated |
| moderate | tolerant + `folding intermediate`, `intermediate`; `unfolded`, `partially unfolded` if corroborated                                                                      |
| strict   | moderate + `bound`, `micelle-bound`, `SLAS micelle-bound`, `reconstituted`, `reconstituted in DPC`                                                                        |

The lists are `PHYSICAL_STATE_*_DENY` in `trizod/bmrb/sample_state.py`.

**Ambiguous values need corroboration.** Depositors use `denatured`,
`partially denatured`, `unfolded` and `partially unfolded` both for a chemically
denatured sample and for a natively unfolded IDP. BMRB 6968, an entity named
"intrinsically disordered alpha-synuclein" in KPi/EDTA/NaCl buffer, is deposited
as `denatured`. These four values are therefore denied only where
`cosolvent_evidence` is true, i.e. where the entry independently names a
perturbing cosolvent. Every other value is denied on the tag alone, which is what
removes the apo-myoglobin molten globule (BMRB 5158). `unfolded` is not on the
tolerant list at all: it is the label canonical IDPs are most often deposited
under.

`cosolvent_evidence` is broader than the cosolvent filter. It searches the entry
title and details, the assembly and entity names and details, and for every
referenced sample its name, details, `_Sample.Solvent_system` and all component
names, including components linked to an entity. Its tokens are those of the
filter plus `SDS` and `GdnCl`, matched as whole words, prefixes or the filter's
patterns, so `urea` does not fire on `urease`. It has neither of the filter's
free-text guards ([Where the filter looks](#where-the-filter-looks)): "no TFE" and a
refolding protocol in GdmCl both count as evidence.

Values such as `native`, `folded`, `intrinsically disordered` and
`partially disordered` are on no deny list (`PHYSICAL_STATE_KEEP`). A value that
no vocabulary knows and that occurs on five or more rows is logged as a warning.

## Keywords

`keywords-blacklist` drops a chain whose searched free text contains a keyword,
case ignored. Keywords are substrings, so `denatur` and `unfold` match
`denatured` and `unfolded`. `bound` is the exception: it is matched as a whole
word, so `unbound` and `boundaries` do not count, while `membrane-bound` does.

`keyword-search-scope` sets the searched fields:

| value              | fields                                                                                                                                          |
| :----------------- | :---------------------------------------------------------------------------------------------------------------------------------------------- |
| `sample` (all tiers) | entry title and details, assembly name and details, entity name and details, and for every referenced sample its name, details and framecode |
| `all`              | the above plus the citation title, `_Citation_keyword` and `_Struct_keywords`                                                                  |

All tiers use `sample`. The citation and structure keywords describe what the
publication is about, not what is in the tube: BMRB 51322, Aβ(1-42) deposited as
`intrinsically disordered`, would be dropped on a citation title about amyloid
fibrils. Shift tables, sample conditions and software records are never searched.

Before `unfold` and `denatur` are matched, phrases in which they mean the
opposite are removed (`KEYWORD_NEGATIONS` in `trizod/trizod.py`):

| keyword   | phrases removed first (case ignored, space and hyphen variants)                                       |
| :-------- | :---------------------------------------------------------------------------------------------------- |
| `unfold`  | `intrinsically unfold…`, `natively unfold…`                                                            |
| `denatur` | `non-denatur…`, `nondenatur…`; `no`, `without`, `absence of` (also `abscence of`) + `denaturant(s)`    |

Only the phrase goes: a second mention in the same text ("thermally unfolded at
60 °C") still matches, as do "pressure unfolded" and "cold-denatured". Unlike the
ambiguous physical states, keywords are not gated on `cosolvent_evidence`: in
free text "unfolded" usually describes a genuinely non-native sample with no
cosolvent (pressure-unfolded, cold-unfolded).

## Perturbing cosolvents

`perturbing-cosolvents` drops a chain whose sample is not aqueous buffer. POTENCI
is parameterised on aqueous random-coil data and the LACS reference tables are
aqueous random-coil shifts, so neither describes a peptide in 50 % TFE. The bias
runs both ways: urea and guanidinium unfold the chain and inflate apparent
disorder, while TFE, HFIP, DMSO and the alcohols induce helix and inflate
apparent order, the worse error for a disorder dataset. Stabilising osmolytes
(TMAO, glycerol) are not on the list. Detergents and lipids have their own filter
([Membrane mimetics](#membrane-mimetics)).

The list (`COSOLVENT_TOKENS` in `trizod/trizod.py`) is the same at tolerant,
moderate and strict; unfiltered uses none. Each token is a filter of its own,
with a column `cosolvent:<token>` and a line in the loss report.

| family       | tokens                                                                                   | matching                                                                                                   |
| :----------- | :--------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| guanidinium  | `guanidin`, `GdmCl`, `Gdn-Hcl`                                                           | substring (`guanidin` reaches guanidine and guanidinium)                                                   |
| urea         | `urea`                                                                                   | whole word, so not "laureate" or "pyridylurea"                                                             |
| TFE          | `TFE`, `trifluoroethanol`                                                                | `TFE` substring (reaches `TFE-d2`); `trifluoroethanol` a spelling-tolerant pattern that also reaches misspellings, spaced forms and `CF3CD2OH` |
| HFIP         | `hexafluoroisopropanol`, `hexafluoro-2-propanol`, `HFIP`                                 | substring; `HFIP` whole word. Never a bare `hexafluoro`, which matches hexafluorophosphate salts           |
| DMSO         | `DMSO`, `dimethyl sulfoxide`, `dimethylsulfoxide`                                        | substring. Never a bare `dimethyl`, which matches DSS, the shift reference                                  |
| alcohols     | `methanol`, `ethanol`, `CD3OH`, `CD3OD`, `MeOH`, `EtOH`                                  | `methanol`/`ethanol` whole words with a substituent guard (not 2-mercaptoethanol, ethanolamine, "2-mercapto ethanol", trifluoroethanol); the others whole words |
| propanols    | `isopropanol`, `2-propanol`, `isopropyl alcohol`, `isoPrOH`, `iPrOH`, `i-PrOH`, `IPA`, `n-propanol`, `1-propanol` | whole words; the `n-`, `1-` and `2-propanol` forms with the substituent guard (not hexafluoro-2-propanol) |
| acetonitrile | `acetonitrile`, `CD3CN`, `ACN`                                                           | `acetonitrile` a pattern that also reaches `acetonitril` and `d3-acetonitrile`, but not the ligand of a copper(I) salt; `CD3CN`, `ACN` whole words (not NaCN) |
| chloroform   | `chloroform`, `CDCl3`, `CHCl3`                                                           | whole words                                                                                                |
| alkanes      | `hexane`, `pentane`                                                                      | patterns that reject DSS (`sila-pentane`) and diols such as "methyl-2,4-pentane diol"                      |
| dioxane      | `dioxane`                                                                                | only when written as at least 1 % of the solvent; at 1–13 mM it is a shift reference                      |

DMSO counts from tolerant up because many DMSO samples are neat DMSO, referenced
against DMSO-d6 rather than DSS. TFA is not on the list: it is an HPLC counterion
at about 0.1 %, and the pH filter covers its acidification.

### Where the filter looks

For every sample the chain's shift table references (every sample of the entry
if it references none), the filter reads:

| field                               | note                                                                    |
| :---------------------------------- | :---------------------------------------------------------------------- |
| `_Sample_component.Mol_common_name` | only components not linked to an entity (no `Entity_ID`)               |
| `_Sample.Solvent_system`            | free text, often a pick-list value such as `trifluoroethanol/water`     |
| `_Sample.Details`                   | free text                                                               |

A chain is flagged if any referenced sample names a token. Each shift table of a
titration is therefore judged on its own sample: the 0 % TFE table of BMRB 15936
passes, its 30 % table does not.

Two guards apply to the two free-text fields, never to a component name:

- **Refolding protocols.** A text that mentions `refold…` does not count for the
  guanidinium and urea tokens. BMRB 19377 describes dissolving inclusion bodies
  in 6 M GdmCl and refolding them before the NMR sample. Helix inducers play no
  part in refolding, so a TFE text that mentions refolding still counts.
- **Negated mentions.** The one word after `no` or `without` is dropped: "no TFE"
  does not count.

**Limits.** Matching ignores concentration (except for dioxane), so a dilute
mention counts, e.g. 0.5 % methanol from a stock solution. A wrong
`Solvent_system` pick-list value is believed. A solvent that is not on the list
is not filtered.

The filter was called `chemical-denaturants`, and the column
`cosolvent_evidence` was called `denaturant_evidence`, in dataset v0.3.0. The old
CLI flag `--chemical-denaturants` no longer exists.

## Membrane mimetics

`exclude-membrane-mimetic` (moderate and strict) drops a chain whose sample is a
membrane mimetic: detergent micelles, bicelles, nanodiscs, liposomes and lipid
bilayers. Micelle- or bilayer-induced order is a mislabelled positive, the same
error the cosolvent filter removes for TFE. The removed chains stay in tolerant,
where `membrane_mimetic_sample` marks them.

The rule is in `trizod/bmrb/membrane.py`; its module docstring gives every case
and exception. A chain's sample is a membrane mimetic when any non-polymer
component of the samples its shift table references (every sample of the entry
if it references none) is:

1. **a bilayer lipid or assembly, at any concentration**: diacyl or ether PC, PG,
   PE, PS or PA with chains ≥ C10 (DMPC, POPC, the IUPAC names, `14:0 PC`),
   cardiolipin, lipid extracts, bicelles, nanodiscs and their scaffold proteins
   (MSP), liposomes and vesicles, amphipols, lipopolysaccharide (LPS);
2. **a dedicated micelle former, at any concentration**: SDS,
   alkylphosphocholines (DPC, FC-10/12/14/16), lysophospholipids (LMPG, LPPG,
   lyso-PC), short-chain phospholipids (DHPC and the 7:0 and 8:0 lipids), LDAO,
   lauroyl sarcosine, CnEm, DTAC, CTAB, or a component named "micelles";
3. **an additive-class detergent at or above its CMC in water**, or with no
   convertible concentration (table below). Digitonin always counts.

Three classes, not one CMC test: CMCs span three orders of magnitude, sub-CMC SDS
already induces helix in disordered chains, and a CMC test on a classic mimetic
turns a deposition unit error into a false "aqueous" label (bmr21013, "DPC
micelle bound RI23", lists DPC at "10 µM"). The additive class exists for soluble
proteins solubilised with a little CHAPS, octyl glucoside or Triton (NALP1 PYD
with 1 mM CHAPS, bmr16670).

| additive (class 3)      | CMC in water (mM)  | MW (g/mol) |
| :---------------------- | -----------------: | ---------: |
| CHAPS                   | 8                  | 614.9      |
| CHAPSO                  | 8 (taken = CHAPS)  | 630.9      |
| octyl glucoside (OG)    | 18                 | 292.4      |
| octyl maltoside (OM)    | 19.5               | 454.5      |
| decyl maltoside (DM)    | 1.8                | 482.6      |
| dodecyl maltoside (DDM) | 0.17               | 510.6      |
| Triton X-100            | 0.24               | 625        |
| Tween-20                | 0.06               | 1228       |
| digitonin               | — (always counts)  | 1229       |

Concentrations come from `_Sample_component.Concentration_val` and `_units`: M,
mM and µM convert directly; %, mg/mL and µg/mL through the molar mass. An amount
(mg, µmol), a bare ratio (w/w, eq) or no value counts as no convertible
concentration. Water CMCs are upper bounds for ionic detergents, which have lower
CMCs in salt.

Which components and fields count:

- **Components.** A component with no `Entity_ID`, or linked to a non-polymer
  entity, is classified by the whole class table. A component linked to a
  polymer entity is normally the studied protein, so it counts only when its name
  holds an explicit mimetic word (micelle, bicelle, nanodisc, liposome, SDS, DPC,
  DHPC, LPPG, LMPG, LDAO, a phospholipid acronym, LPS, a nanodisc scaffold such as
  MSP1D1). Protein names such as "MSP1-19", "Sds3 CTD" or lipid-transfer proteins
  do not count. A mixture deposited as one name ("DMPC/DHPC") is classified part
  by part.
- **Sample-level fallback.** A sample also counts when its `_Sample.Type` names a
  mimetic (micelle, bicelle, liposome, membrane, nanodisc; not "reverse micelle"
  or "liquid crystal"), or when `_Sample.Details`, `_Sample.Solvent_system` or
  `_Sample.Name` holds an explicit mimetic word that is not negated ("absence
  of", "without", "free of", "no", "not containing", "-free"). "SDS-PAGE" does not
  count.
- **Reverse micelles** are no sample-level evidence: a reverse micelle holds the
  protein in its water pool (calmodulin in CTAB, bmr36005), and two depositions call
  a PEG/hexanol alignment medium one. A `_Sample.Type` that names one is not read,
  and "reverse micelle" is removed from the three free-text fields and from the name
  of a component linked to a polymer before matching. A component judged by the
  whole class table is not screened for it: a surfactant such as CTAB counts, and so
  does a component named "reverse micelles".
- **Alignment media.** A sample used only for anisotropic experiments, next to
  one that is not, is an RDC alignment sample and is not judged when the chain
  cites another sample. A CnEm component does not count when its sample also
  holds an n-alkanol, or is a "liquid crystal" without phospholipid.
- **Not mimetics.** Bile acids (cholate), acyl-CoA, lysozyme and lipid II.
- **Reviewed entries.** Titles are never matched automatically.
  `trizod/dataset/data/membrane_overrides.tsv` lists entries and chains reviewed
  against their NMR-STAR files: a mimetic named only outside the sample fields, a
  detergent outside the class table, or an integral membrane protein whose
  deposition names no mimetic (class `unnamed mimetic`). Rows of class `aqueous`
  clear a reviewed false positive.

**Limits.** A mimetic named only in text the rule does not read (a citation, a
bare "detergent") or only in a title not yet reviewed is missed; titles of
tolerant and unfiltered chains were not reviewed. A bare "MSP" linked to a
polymer is not counted (bmr30639). Known false positive: bmr34151.

## Paramagnetic samples

`exclude-paramagnetic` (tolerant and up) drops a chain whose `_Assembly.Paramagnetic`
or `_Entity.Paramagnetic` is `yes`. Paramagnetic centres shift resonances far
from their random-coil values, so the scores would be meaningless.

## Offset rejection and the post-filter

After scoring, `pipeline.postfilter_dataframe()` drops a chain when:

- its score could not be computed;
- it fails a backbone-shift minimum, counted again on the shifts actually scored;
- with `reject-shift-type-only` off (moderate, strict), any backbone atom type
  has an offset above `max-offset`.

`max-offset` limits the absolute POTENCI/AIC residual offset of each backbone
atom type, the column `off_<atom>_sigma`. It is in sigma units, not ppm: the ppm
offset divided by the atom's `REFINED_WEIGHTS` value (`trizod/constants.py`).
3 σ is about 0.59 ppm for CA and 0.08 ppm for HA. An offset strictly above the
limit is set to NaN in `off_<atom>_sigma`. The LACS offset
(`lacs_off_<atom>_ppm`) and the total offset (`total_off_<atom>_ppm`) are not
checked.

With `reject-shift-type-only` on (unfiltered, tolerant), only the offending atom
type is left out of the scores; the chain stays unless its remaining shifts fail
a backbone-shift minimum.

`max-offset` has no effect when no POTENCI/AIC offset is fitted:
`--rereference-mode none` or `lacs`, or `--no-offset-correction`. See
[lacs.md](lacs.md) for the LACS step.

## Annotation columns

The scoring run writes these columns on every chain at every tier.

| column                    | meaning                                                                                                                                       | read by                             |
| :------------------------ | :-------------------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------- |
| `physical_state`          | `_Entity_assembly.Physical_state` of the chain's entity assembly, lower-cased, or null                                                       | `physical-state-blacklist`          |
| `cosolvent_evidence`      | the entry names a perturbing cosolvent (see [Physical state](#physical-state))                                                               | the ambiguous physical states       |
| `sample_state_evidence`   | `solution`, `solid` or `unknown` (see [Experimental method](#chains-with-no-subtype-method-fallback))                                        | `method-fallback`                   |
| `pressure_bar`            | sample pressure in bar; null when not recorded or the unit is unknown, never a default (a deposited "1 Pa" stays 1e-5 bar)                   | `max-pressure-bar`                  |
| `membrane_mimetic`        | every mimetic class recognised in the chain's samples, `;`-joined, counted or not (a sub-CMC CHAPS is still named)                          | nothing                             |
| `membrane_mimetic_sample` | the class rule's verdict                                                                                                                      | `exclude-membrane-mimetic`          |
| `temperature_placeholder` | the deposited temperature was the 273 K placeholder; `temperature` is then the 298 K default, or missing at strict                           | strict, through `default-conditions` |
| `pH_imputed`              | `pH` is the 7.0 default, not deposited; false at strict                                                                                      | nothing                              |
| `temperature_imputed`     | `temperature` is the 298 K default: not deposited or the 273 K placeholder; false at strict                                                  | nothing                              |
| `ionic_strength_imputed`  | `ionic_strength` is the 0.1 M default: not deposited or 0 without a unit; false at strict                                                    | nothing                              |

### Assembly-composition columns

`trizod dataset build` (`trizod/dataset/composition.py`) adds columns that
describe the entry's molecular composition. Only `is_bound` removes anything: it
drives the bound-complex removal of the dataset build. `is_bound` is true for an
entry with a non-polymer entity (ligand, metal, cofactor), a nucleic-acid entity,
or an assembly of more than one distinct entity other than water; homo-oligomers
are not bound. `n_copies` is a conservative lower bound on the copies of one
polymer entity in an assembly, read from the magnetic-equivalence groups, then
the physical states, then the conformer names of the assembly rows. The release's
[column dictionary](dataset/columns.md) describes every column, and
[dataset-construction.md](dataset/dataset-construction.md) the build step.

## Seeing what each filter removes

Every scoring run prints a loss report (`print_filter_losses()` in
`trizod/pipeline.py`) in three blocks: "Pre-computation filtering results",
"Rejected offsets stats" and "Post-computation filtering results". Each
criterion has two counts:

- **filtered**: chains this criterion rejects, whether or not another criterion
  also rejects them. Criteria overlap, so these do not add up.
- **unique**: chains only this criterion rejects, i.e. the chains the tier would
  gain without it. The `missing values` gate counts as a criterion.

Keywords and cosolvents are listed one token per line.
