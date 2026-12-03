# TriZOD Filtering Reference

TriZOD filters peptide shift data entries from the BMRB database using
configurable criteria. The `--filter-defaults` CLI argument sets default values
for all filters at one of four stringency levels: `unfiltered`, `tolerant`,
`moderate`, and `strict`. Individual filters can be overridden with their
respective CLI arguments.

A list option takes one value per flag; repeat the flag for several values
(`--keywords-blacklist denatur --keywords-blacklist unfold`). An empty value
(`--keywords-blacklist ""`) clears a keyword, cosolvent or physical-state list;
for the two experiment-method lists `""` is a sentinel (see their rows below).
A keyword or cosolvent token may not be spelled like a filter, a column of the
peptide frame (`pH`, `paramagnetic`, ...) or another keyword or token: each
becomes a column and a filter of its own, so the run stops with an error.

## Filter Descriptions

| Filter                       | Description                                                                                                                                                                                 |
| :--------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| temperature-range            | Minimum and maximum temperature in Kelvin.                                                                                                                                                  |
| ionic-strength-range         | Minimum and maximum ionic strength in Mol.                                                                                                                                                  |
| pH-range                     | Minimum and maximum pH.                                                                                                                                                                     |
| unit-assumptions             | Assume units for temperature and ionic strength if they are not given; if off, such entries are excluded.                                                                                   |
| unit-corrections             | Correct temperature and ionic strength values if the unit is most likely wrong.                                                                                                             |
| default-conditions           | Assume standard conditions if pH (7), ionic strength (0.1 M) or temperature (298 K) are missing; if off, such entries are excluded.                                                        |
| peptide-length-range         | Minimum peptide sequence length; given twice, minimum and maximum (`--peptide-length-range 5 --peptide-length-range 100`).                                                                 |
| min-backbone-shift-types     | Minimum number of different backbone shift types (max 7).                                                                                                                                   |
| min-backbone-shift-positions | Minimum number of positions with at least one backbone shift.                                                                                                                               |
| min-backbone-shift-fraction  | Minimum fraction of positions with at least one backbone shift.                                                                                                                             |
| max-noncanonical-fraction    | Maximum fraction of non-canonical amino acids (X count as arbitrary canonical) in the amino acid sequence, inclusive (1 in 40 passes 0.025).                                               |
| max-x-fraction               | Maximum fraction of X letters (arbitrary canonical amino acid) in the amino acid sequence.                                                                                                  |
| keywords-blacklist           | Exclude entries with any of these keywords as a substring of one of the searched free-text fields, case ignored. See "Keyword search scope" below — the search is field-scoped, not a scan of the whole BMRB file. `unfold`/`denatur` skip the phrases "intrinsically/natively unfolded", "non-denaturing" and "no/without/absence of denaturant" (see "Negated and IDP phrases"). |
| keyword-search-scope         | Which free-text fields `keywords-blacklist` searches: `sample` (default) or `all`. See "Keyword search scope".                                                                              |
| physical-state-blacklist     | Exclude entries whose `_Entity_assembly.Physical_state` **exactly equals** one of these values (case ignored, whitespace stripped), resolved to the entity assembly of the row being filtered. Four ambiguous values are denied only where the entry independently names a perturbing cosolvent. See "Physical state". |
| perturbing-cosolvents        | Exclude entries naming any of these chemicals, case ignored, in the samples the scored shift table references: `_Sample_component.Mol_common_name` of components that are not the studied polymer itself (no `Entity_ID`), `_Sample.Solvent_system` and `_Sample.Details`. Renamed from `chemical-denaturants` — see "Perturbing cosolvents" and "Where the filter looks". Distinct from `cosolvent_evidence`, which is broader and never filters. |
| exp-method-whitelist         | Include only entries with any of these keywords as substring of the experiment subtype, case ignored. `""` is a sentinel meaning "accept a *missing* subtype", never a search term. The tiers use `structure`, which also matches the singular `NMR, 1 STRUCTURE` (until 0.4.2 `structures`, which did not). |
| exp-method-blacklist         | Exclude entries with any of these keywords as substring of the experiment subtype, case ignored. `""` is a sentinel meaning "reject a *missing* subtype", even where the whitelist's `""` admits one (a `require-solution` re-admission still applies), never a search term. Unlike for the keyword, cosolvent and physical-state lists, `--exp-method-blacklist ""` does not clear the list: it replaces the tier's list with that sentinel. |
| method-fallback              | What to do about entries with no `_Entry.Experimental_method_subtype` at all: `off`, `reject-solid` or `require-solution`. See "Undeclared experimental method".                            |
| exclude-paramagnetic         | Exclude entries flagged as paramagnetic in the BMRB assembly or entity metadata. Paramagnetic samples cause massive chemical shift perturbations that make Z-score computation meaningless. |
| max-pressure-bar             | Exclude entries whose scored shift table's sample condition list records a pressure **at or above** this value, in bar (`pressure_bar`). A pressure that is not recorded passes as ambient. See "Condition rules (2026-11)". |
| exclude-membrane-mimetic     | Exclude entries whose sample is a membrane mimetic by the class rule of `trizod/bmrb/membrane.py` (`membrane_mimetic_sample`). See "Condition rules (2026-11)". |
| max-offset                   | Maximum valid offset correction for any random coil chemical shift type. Compared against the `off_<atom>_sigma` columns, which are in **sigma units** — means of `(observed - POTENCI) / REFINED_WEIGHTS[atom]`, not ppm. Multiply by `REFINED_WEIGHTS[atom]` for ppm (e.g. 3 sigma is ~0.59 ppm for CA, ~0.08 ppm for HA). The ppm siblings `lacs_off_<atom>_ppm` and `total_off_<atom>_ppm` are **not** what this threshold sees. |
| reject-shift-type-only       | Upon exceeding the maximal offset set by `--max-offset`, exclude only the backbone shifts exceeding the offset instead of the whole entry.                                                  |

## Keyword Search Scope

`keywords-blacklist` does **not** scan the whole NMR-STAR file. It substring-matches
(case-insensitively) against a fixed list of free-text fields, resolved for the
entity assembly of the row being filtered:

| group             | fields                                                                                     |
| :---------------- | :----------------------------------------------------------------------------------------- |
| sample-descriptive | entry title, entry details, assembly name, assembly details, entity name, entity details, and for every referenced sample: sample name, sample details, sample framecode |
| paper-topic       | citation title, citation keywords (`_Citation_keyword`), structure keywords (`_Struct_keywords`) |

Everything else — the shift tables, sample conditions, experiment lists, software
records, comments — is never searched.

The distinction between the two groups matters: the paper-topic fields describe what
the *publication* is about, not what is in the NMR tube. A study titled "protein-protein
interactions of X" that deposits free, unbound X will match a keyword such as
`interacti` on its citation metadata alone.

`--keyword-search-scope` selects the group:

| value              | fields searched                                    |
| :----------------- | :------------------------------------------------- |
| `sample` (default) | sample-descriptive only                            |
| `all`              | sample-descriptive **and** paper-topic              |

All four tiers default to `sample`. Measured justification: all 46 strict hits of the
former `interacti` keyword came from `_Citation_keyword`/`_Struct_keywords`, none from
any sample-descriptive field, and only 41 % had an independent bound-complex signal.
Topic matching also demonstrably drops good data — BMRB 51322 (Aβ(1-42), whose own
`Physical_state` is `intrinsically disordered`) is dropped purely on a citation title
about amyloid fibrils.

### Whole-word keywords

Keywords are substrings by default, which is what makes prefixes such as `denatur` and
`unfold` match `denatured`/`unfolded`. `bound` is the one exception: it is matched as a
whole word, because 22 moderate rows match it *exclusively* through `unbound` or
`boundaries` — "Unbound Med25ACID", "Human Pdx1 Homeodomain in the Unbound State",
"Noncanonical Domain Boundaries" — i.e. exactly the free-state depositions the strict
tier wants to keep. `-bound` compounds such as "membrane-bound" still match.

`interacti` was **removed** from the strict tier and replaced by the phrases
`in complex with` / `complexed with`, matched on sample-descriptive fields only.

### Negated and IDP phrases

`unfold` and `denatur` stay prefixes, but before they are matched two phrase
families are removed from the text (`KEYWORD_NEGATIONS`, `trizod/trizod.py`),
because in them the prefix says the opposite of what the keyword tests:

| keyword   | phrases removed first (case ignored, space/hyphen variants)            | example |
| :-------- | :---------------------------------------------------------------------- | :------ |
| `unfold`  | `intrinsically unfold…`, `natively unfold…`                              | bmr6436 "natively unfolded Xc4149"; the synuclein depositions 15298, 16300, 16301 |
| `denatur` | `non-denatur…`, `nondenatur…`, `non denatur…`; `no`/`without`/`absence of`/`abscence of` + `denaturant(s)` | bmr27021 medin "in non-denaturing conditions"; bmr5076 YB1 cold shock domain "unfolded states … No denaturants are added" |

Only the phrase goes: a second, genuine mention in the same text ("… thermally
unfolded at 60 °C") still matches, and "pressure unfolded", "cold-denatured",
"partially unfolded" are untouched. The 2026-10 audit's exact what-if put the
effect at +4 moderate chains (all > 50 % disordered, one of them a training
representative, 6436) and +0 strict; because `denatur` is also on the tolerant
list, 27021 changes tolerant membership as well. No pinned test chain is
affected. The absent-denaturant phrases were added in review: they re-admit
5076_1_1_1 and 5076_2_1_1 at tolerant (their only `denatur` hit; `unfold` still
excludes them from moderate up), while bmr17513, which says "in the abscence of
denaturant" *and* "ambient and denaturing conditions", still matches.

The keywords are deliberately **not** gated on `cosolvent_evidence`, unlike the
ambiguous physical states. The physical-state rule reads a controlled tag, where
"unfolded" is often an IDP label; the keyword reads free text, where "unfolded"
usually describes a genuinely non-native sample with no cosolvent at all —
pressure-unfolded ubiquitin (52344), the drkN SH3 unfolded state (25500/25501),
a cold-unfolding design (30970). Gating re-admitted 33 such moderate chains in
the same what-if.

## Perturbing Cosolvents

This filter was called `chemical-denaturants` until 2026-08, and the annotation
column beside it was called `denaturant_evidence`. Both were renamed
(`--perturbing-cosolvents`, `cosolvent_evidence`) because the old name described
half the list and misdescribed the other half.

**1. The predicate is not denaturation.** What the filter actually tests is *the
sample is not aqueous buffer, so the reference is out of domain*. POTENCI is
parameterised on aqueous random-coil data and the LACS reference tables are
Wishart's aqueous random-coil shifts, so neither has anything to say about a
peptide in 50 % TFE — regardless of whether that peptide is folded, unfolded or
helical. Urea, GdmCl, TFE, DMSO and HFIP all satisfy that predicate; only urea
and the guanidinium salts are denaturants.

**2. The direction of the error is opposite within the one filter.** Urea and
GdmCl unfold the chain and so inflate apparent **disorder**. TFE, HFIP and DMSO
drive helix formation and so inflate apparent **order** — a mislabelled
positive, which is the worse failure for a disorder dataset. Calling the whole
family "denaturants" invites a reader to assume every excluded entry would
otherwise have scored spuriously disordered; that is wrong for three of the
five, and those three are the dangerous ones.

**3. It removed a live name collision.** `chemical-denaturants` (a per-tier
filter token list) and `denaturant_evidence` (a tier-independent annotation
column, from `sample_state.has_cosolvent_evidence()`, used to corroborate an
ambiguous deposited `denatured` / `unfolded` physical state) meant different
things under near-identical names.

"Cosolvent" is the umbrella term the protein-folding literature already uses for
all five, and "perturbing" is what separates them from the **stabilising**
osmolytes — TMAO, glycerol — which this filter deliberately does **not** exclude.
The argument is emphatically *not* "TFE is not a denaturant": Buck 1998 (Q Rev
Biophys **31**:297) opens by noting that alcohol cosolvents "have been used for
many decades to denature proteins".

**Compatibility.** The deprecated alias `--chemical-denaturants` was removed in
0.4.3. The `filter_defaults` key (`"perturbing-cosolvents"`) and the emitted column
(`cosolvent_evidence`) never had an alias; v0.3.0 of the released dataset keeps the
old column name at its own Zenodo version.

The token values themselves (`urea`, `guanidin`, `TFE`, `DMSO`, `HFIP`, …) and
the per-chemical boolean columns in `scores.json`, which are named after the
chemical, are unchanged.

### Where the filter looks

Until 2026-10 the filter read only `_Sample_component.Mol_common_name`.
`_Sample.Solvent_system` was not parsed and `_Sample.Details` fed only the
`cosolvent_evidence` annotation, so three pinned test chains and at least four
strict training representatives passed in a cosolvent: `50683_1_1_1` (component
misspelt `Triflouroethanol`, 17.5 % v/v), `34568_1_1_1` (Solvent_system
`trifluoroethanol/water`, no component), `36154_1_1_1` (10 % v/v DMSO written only
in Details), and 19859 / 30481 / 34011 / 34322 (TFE in Solvent_system/Details).
The filter now searches, for every sample the row's shift table references:

| field | how |
| :---- | :-- |
| `_Sample_component.Mol_common_name` | components that are not the studied polymer (no `Entity_ID`), as before |
| `_Sample.Solvent_system` | free text; often an ADIT-NMR pick-list value (`trifluoroethanol/water`, 173 entries; `DMSO`; `methanol`) |
| `_Sample.Details` | free text |

The matching rules are the same for all three (substring, or whole word for
`WORD_BOUNDARY_COSOLVENTS`, or a pattern for `COSOLVENT_PATTERN_RES`). Two guards
apply to the free-text fields only, never to a component name:

- **Refolding protocols.** A Details/Solvent_system text that mentions
  `refold…` does not count for the denaturant tokens (`guanid…`, `GdmCl`,
  `Gdn-Hcl`, `urea`). bmr19377 — a pinned test chain, IL-10 — narrates
  dissolving inclusion bodies in 6 M GdmCl and refolding them before an NMR
  sample in phosphate buffer; bmr50471 describes "a mild unfolding-refolding step
  using guanidine hydrochloride" for H/D back-exchange. Helix inducers play no
  part in refolding, so a TFE text that also mentions refolding still counts.
- **Negated mentions.** The one word after `no` / `without` is dropped:
  bmr15936's 0 % point of a TFE titration has Details "no TFE
  (2,2,2-trifluoroehtanol)" and Solvent_system `water`.

**Multi-sample entries.** The samples searched are the ones the row's shift
table references — `_Chem_shift_experiment.Sample_ID`, else the `Sample_ID` of the
experiments it lists (`BmrbEntry.get_peptide_shifts`) — so each shift table of a
titration is judged on its own sample (15936: the 0 % table passes, the 30 % table
does not). A row is flagged if **any** referenced sample names a cosolvent. Only
when a shift table references no sample at all does the filter fall back to every
sample of the entry, i.e. to entry-level behaviour; nothing in the deposition
says which sample was used then.

**Known limits.** Matching is ungated by concentration, so dilute mentions count
(0.5 % methanol from an oleate stock in 19921; 1.7 % DMSO-d6 from a ligand stock).
Solvent_system pick-list values can be wrong: 19202 selects
`trifluoroethanol/water` while its Details and components describe 90 % H2O/10 %
D2O. A solvent that is not in the token list is not filtered.

## Physical State

`_Entity_assembly.Physical_state` is the depositor's own label for the conformational
state of the studied molecule. It is emitted as the `physical_state` column at **all
four tiers**, resolved to the entity assembly of the row being filtered (an entry-wide
OR over-filters by 10–28 rows per tier), and matched **exactly** — never as a
substring, because `partially denatured` and `not denatured` are both deposited values
that a substring rule on `denatured` would get wrong.

| tier       | additionally denied                                                                                                                  |
| :--------- | :----------------------------------------------------------------------------------------------------------------------------------- |
| unfiltered | — (column emitted, nothing denied)                                                                                                   |
| tolerant   | `misfolded`, `non-native`, `aggregated`, `amyloid`, `amyloid fibril(s)`, `fibril(s)`, `fibrillar`, `molten globule`; **plus** `denatured`, `partially denatured` *only where corroborated* |
| moderate   | + `folding intermediate`, `intermediate`; **plus** `unfolded`, `partially unfolded` *only where corroborated*                        |
| strict     | + `bound`, `micelle-bound`, `SLAS micelle-bound`, `reconstituted`, `reconstituted in DPC`                                            |

`unfolded` / `partially unfolded` are absent from the **tolerant** list entirely — not
even a corroborated hit removes them there. The tolerant tier is meant to be permissive,
and `unfolded` is the label canonical IDPs are most often deposited under.

### Ambiguous states need corroboration

Four of the deposited values are **ambiguous depositor vocabulary**
(`PHYSICAL_STATE_AMBIGUOUS` in `trizod/bmrb/sample_state.py`):

    denatured   partially denatured   unfolded   partially unfolded

Depositors use them both for a chemically denatured sample *and* for a natively
unfolded IDP. BMRB **6968**, whose entity is literally named *"intrinsically disordered
alpha-synuclein"* and whose buffer is KPi/EDTA/NaCl, is deposited as `denatured`.
`tests/test_physical_state.py::test_alpha_synuclein_survives_the_tolerant_deny_list`
pins that it must not be dropped.

So these four are denied **only when the entry independently names a perturbing
cosolvent**. Everything else in the deny list stands on the tag alone — which is what
still removes BMRB **5158** (apo-myoglobin molten globule, 52 % of its residues scored
ordered and a `train_tier=moderate` chain in v0.3.0), **5119** and **16948**.

The corroborating signal is `has_cosolvent_evidence()`, surfaced as the
tier-independent **`cosolvent_evidence`** column (called `denaturant_evidence` before
2026-08; see "Perturbing cosolvents" for why). It is deliberately not a filter policy
but a statement about what was in the tube:

| | |
| :-- | :-- |
| tokens | `guanidin*`, `gdm*`, `hexafluoroisopropanol*`, `hexafluoro-2-propanol*` (prefixes, so `guanidine`/`guanidinium`/`GdmCl` and the `-d2` spellings all match), the whole words `urea`, `TFE`, `HFIP`, `DMSO`, `dimethyl sulfoxide`, `dimethylsulfoxide`, `SDS`, `Gdn-HCl`, `GdnCl`, the spelling-tolerant trifluoroethanol, and every alcohol and organic solvent of the tier filter (`sample_state.ORGANIC_SOLVENT_TOKENS`), matched by the same rules |
| matching | word-boundary anchored and case-insensitive, so `urea` cannot fire on `urease` |
| searched | entry title & details, assembly name & details, entity name & details, and for every referenced sample its name, details, `_Sample.Solvent_system` and **all** `_Sample_component.Mol_common_name` values — including components that carry an `Entity_ID`, unlike the `perturbing-cosolvents` filter |

**What corroboration costs and buys.** Three candidate rules, measured on the 17,843-row
pre-filter frame as `filtered (unique)` — same definitions as in "Measured impact":

| rule                                        | tolerant  | moderate  | strict    |
| :------------------------------------------ | :-------- | :-------- | :-------- |
| deny on the tag alone                        | 214 (65)  | 323 (46)  | 331 (14)  |
| **deny only where corroborated** (shipped)   | 180 (39)  | 221 (12)  | 229 (4)   |
| never deny an ambiguous value                | 41 (20)   | 45 (11)   | 53 (4)    |

The shipped rule therefore costs **39 / 12 / 4** rows that nothing else removes, against
**65 / 46 / 14** for the tag-alone rule. What it still catches is the case the mechanism
was built for: the rows it uniquely removes are dominated by `molten globule` (18
tolerant, 10 moderate), i.e. 5158 and its siblings.

**What it retains**, in the tiers of the 2026-08 build:

| | unfiltered | tolerant | moderate | strict |
| :------------------------------------------ | ---------: | -------: | -------: | -----: |
| records carrying one of the four values      |        238 |       77 |       28 |      5 |
| — of them, with no perturbing cosolvent anywhere |     96 |       72 |       28 |      5 |
| records retained that a tag-alone rule would delete | n/a | **24** | **28** | **5** |

The `unfiltered` tier applies no deny list, so its 238 rows are the raw population: 142
of them do name a perturbing cosolvent and are the cases the rule is meant to catch. The retained
records are the ones the dataset exists for — at tolerant they include α-synuclein
(6968, 16342), the yeast SNAREs Snc1/Sso1 (4286/4287) and the Myc bHLHZip domain
(27704); at moderate they add endosulfine α (15136), NS5A D2 (15225), ACTR/CBP
(15397/15398), the T-cell-receptor ζ chain (15409), γ-synuclein (7244), Tau
(52309/52401), HMGA1 (7279) and α-synuclein again (25227/25228).

### Values that can never be denied

`PHYSICAL_STATE_KEEP` lists the values that no tier may ever deny;
`intrinsically disordered` (224 records in the unfiltered tier of the 2026-08 build) and
`partially disordered` (50) are the signal the dataset exists to capture. The vocabulary
is depositor free text with a long tail (47 distinct non-null values), so any value that
is unknown to all three vocabularies and occurs on five or more rows is logged as a
warning rather than silently ignored. On that corpus nothing warns: only
`microcrystalline` (3 records) and `solid state` (1) are unaccounted for, and both
describe the *physical form* of the sample, which `sample_state_evidence` handles
instead.

## Undeclared Experimental Method

24 % of BMRB entries never filled in `_Entry.Experimental_method_subtype`; 4,466 rows /
4,103 entries used to be dropped from the strict tier for that reason alone — 90.8 % of
everything the strict method filter rejects, and 90.7 % of them deposited before 2006.
`--method-fallback` decides those rows on what the deposition actually says about the
sample, via the `sample_state_evidence` column (`solution` / `solid` / `unknown`), which
is derived from `_Sample.Type`, `_Experiment.Sample_state` and the experiment names.

| value                          | effect                                                                                                     |
| :----------------------------- | :---------------------------------------------------------------------------------------------------------- |
| `off` (unfiltered)             | the whitelist alone decides — "unfiltered" stays the raw corpus                                            |
| `reject-solid` (tolerant, moderate) | any row with `solid` evidence is rejected, whatever its declared subtype says; rows with **no** subtype and `solution` or `unknown` evidence stay in |
| `require-solution` (strict)    | rows with **no** subtype are admitted only on `solution` evidence, **and** any row with `solid` evidence is rejected whatever its declared subtype says |

Both non-`off` values share the refined solid veto. Until v0.4.0, `reject-solid` vetoed
only rows with **no** subtype, so BMRB 27211 (P. horikoshii TET2: subtype `solution`, all
five samples `_Sample.Type = solid`) stayed a moderate-tier training chain.

The fallback never applies to a subtype that is present but uninformative: doing so would
walk `X-RAY DIFFRACTION` and `THEORETICAL` rows into the tiers on `_Sample.Type ==
'solution'`. A bare `NMR` subtype (BMRB 16206, 19185) is therefore rejected from
tolerant up, although its sample evidence may say solution.

Bicelles, micelles and liquid crystals count as **solution** — they are isotropic
solution NMR. The solid verdict is the *refined* veto: solid evidence **and** no
solution-type experiment name, so a real solution structure with a mis-typed
`_Sample.Type` (e.g. BMRB 34067, "Solution structure of the RBM5 OCRE domain") is not
lost. `HSQC`/`HMQC` and the proton-detected `hNCO`/`hCANH` names are not treated as
solution evidence, because fast-MAS solid-state work runs them too.

Over the 17,843-row candidate frame, `sample_state_evidence` resolves to **solution** on
17,449 rows and **solid** on 394. The refined veto is what makes that split conservative:
the naive veto (solid evidence alone, ignoring the experiment names) has 37.5 % measured
precision. With the fallback in place, the strict method criterion rejects 461 rows in
total and only 49 of them are rejected by nothing else — down from 4,466 rows dropped for
an absent tag before.

## Filter Defaults by Stringency Level

| Filter                       | unfiltered  | tolerant                                | moderate                                | strict                                                                                         |
| :--------------------------- | ----------- | --------------------------------------- | --------------------------------------- | ---------------------------------------------------------------------------------------------- |
| temperature-range            | [-inf,+inf] | [263,333]                               | [273,323]                               | [273,313]                                                                                      |
| ionic-strength-range         | [0,+inf]    | [0,7]                                   | [0,5]                                   | [0,0.5]                                                                                        |
| pH-range                     | [-inf,+inf] | [2,12]                                  | [4,10]                                  | [6,8]                                                                                          |
| unit-assumptions             | Yes         | Yes                                     | Yes                                     | No                                                                                             |
| unit-corrections             | Yes         | Yes                                     | No                                      | No                                                                                             |
| default-conditions           | Yes         | Yes                                     | Yes                                     | No                                                                                             |
| peptide-length-range         | [5,+inf]    | [5,+inf]                                | [10,+inf]                               | [15,+inf]                                                                                      |
| min-backbone-shift-types     | 1           | 2                                       | 3                                       | 4                                                                                              |
| min-backbone-shift-positions | 3           | 3                                       | 8                                       | 12                                                                                             |
| min-backbone-shift-fraction  | 0.0         | 0.0                                     | 0.6                                     | 0.8                                                                                            |
| max-noncanonical-fraction    | 1.0         | 0.1                                     | 0.025                                   | 0.0                                                                                            |
| max-x-fraction               | 1.0         | 0.2                                     | 0.05                                    | 0.0                                                                                            |
| keywords-blacklist           | []          | ['denatur']                             | ['denatur', 'unfold', 'misfold']        | ['denatur', 'unfold', 'misfold', 'bound', 'in complex with', 'complexed with']                 |
| keyword-search-scope         | sample      | sample                                  | sample                                  | sample                                                                                         |
| physical-state-blacklist     | []          | tolerant deny list (see "Physical state") | + unfolded / intermediate             | + bound / reconstituted                                                                        |
| ↳ ambiguous values           | —           | corroborated only                       | corroborated only                       | corroborated only                                                                              |
| perturbing-cosolvents        | []          | `COSOLVENT_TOKENS` (below)              | `COSOLVENT_TOKENS` (below)              | `COSOLVENT_TOKENS` (below)                                                                     |
| exp-method-whitelist         | ['', '.']   | ['','solution', 'structure']            | ['','solution', 'structure']            | ['solution', 'structure']                                                                      |
| exp-method-blacklist         | []          | ['solid']                               | ['solid']                               | ['solid']                                                                                      |
| method-fallback              | off         | reject-solid                            | reject-solid                            | require-solution                                                                               |
| exclude-paramagnetic         | No          | Yes                                     | Yes                                     | Yes                                                                                            |
| max-pressure-bar             | +inf        | 400                                     | 400                                     | 400                                                                                            |
| exclude-membrane-mimetic     | No          | No                                      | Yes                                     | Yes                                                                                            |
| max-offset                   | +inf        | 3                                       | 3                                       | 2                                                                                              |
| reject-shift-type-only       | Yes         | Yes                                     | No                                      | No                                                                                             |

### The cosolvent token list

`COSOLVENT_TOKENS` (`trizod/trizod.py`) is **identical at tolerant, moderate and
strict**; `unfiltered` filters nothing. The tokens, matched case-insensitively
against the fields listed under "Where the filter looks":

| family | tokens | why several spellings |
| :----- | :----- | :-------------------- |
| guanidinium | `guanidin`, `GdmCl`, `Gdn-Hcl` | `guanidin` carries the filter (it reaches `guanidine` and `guanidinium`); the two acronyms remove **zero** rows that another filter does not already remove, at every tier, and are kept only as insurance against a deposition spelled without the word "guanidine" |
| urea | `urea` | word-boundary matched, see below |
| TFE | `TFE`, `trifluoroethanol` | `'trifluoroethanol'` does not contain `'tfe'`. `trifluoroethanol` is a spelling-tolerant pattern, `trifl?(uo\|ou\|u\|o)r?[ -]*o?[ -]*ethanol` or the formula `cf3c[hd]2o[hd]`, reaching `Triflouroethanol` (bmr50683), `trifluorethanol`, `trifluroethanol`, `trifluethanol` (bmr5837, 30 %), `Trifluoro Ethanol D2OH` (bmr15559/15579/15580, 50 % v/v) and `CF3CD2OH` (bmr4723/4724, bmr15937, 50 %) — which replaced the former literal `trifluoro ethanol` token |
| HFIP | `hexafluoroisopropanol`, `hexafluoro-2-propanol`, `HFIP` | three tokens rather than a bare `hexafluoro`, which also matches bmr7375's `tetrakis(acetonitrile)copper(I) hexafluorophosphate` (1.8 mM, a Cu(I) source) |
| DMSO | `DMSO`, `dimethyl sulfoxide`, `dimethylsulfoxide` | never a bare `dimethyl`: it matches DSS, the shift reference standard |
| alcohols | `methanol`, `ethanol`, `CD3OH`, `CD3OD`, `MeOH`, `EtOH` | added 2026-10: melittin in 100 % methanol (26334) and ubiquitin in 45 % methanol at 2,500 bar (18611) passed every check. The deuterated and abbreviated spellings contain no `methanol`/`ethanol` (15323 `CD3OH` 100 %, 25162 `CD3OD` 33 %, 5580 `MeOH` 37 %, 51165 `EtOH`); `EtOH` is a whole word, so it does not fire inside "acetohydroxamic acid" |
| propanols | `isopropanol`, `2-propanol`, `isopropyl alcohol`, `isoPrOH`, `iPrOH`, `i-PrOH`, `IPA`, `n-propanol`, `1-propanol` | bmr17810 (`isopropyl alcohol`, 25 %), bmr50767 (`isoPrOH`, 50 %), bmr15380 (`15% IPA`); whole words, so `isopropanol` does not fire inside hexafluoroisopropanol |
| acetonitrile | `acetonitrile`, `CD3CN`, `ACN` | a spelling-tolerant pattern that also reaches `acetonitril`, `d3-acetonitrile` and `2:1acetonitrile-d3`, but not the ligand of bmr7375's copper(I) salt; `CD3CN` and `ACN` are whole words, so `ACN` does not fire inside NaCN |
| chloroform | `chloroform`, `CDCl3`, `CHCl3` | whole words |
| alkanes | `hexane`, `pentane` | patterns that reject DSS (`sila-pentane`) and the diols (bmr30088 `methyl-2,4-pentane diol`) |
| dioxane | `dioxane` | only where the text gives it as at least 1 % of the solvent: at 1–13 mM it is the shift reference (bmr15447, 15565) |

`methanol`, `ethanol` and the propanols named `n-`, `1-` or `2-propanol` are matched as
**whole words** with a substituent guard (`sample_state.alcohol_pattern`): `ethanol`
must not fire on 2-mercaptoethanol, ethanolamine or trifluoroethanol, nor on the spaced
spellings the reducing agent is really deposited under — `2-mercapto ethanol` (30782),
`B mercapto ethanol` (27165), `beta-mercapto-ethanol` (26700) — nor on a bracketed ligand
name such as `(3-methylphenyl)methanol`. The same patterns serve `cosolvent_evidence`, so the
annotation and the filter agree on what methanol is.

The other alcohols and organic solvents without a pattern are plain **whole words**
(`WORD_BOUNDARY_COSOLVENTS`), and so are two other tokens: `urea`, because as a substring
it fires on "palmitate, la**urea**te, and stearate" (bmr50434) and on "bis-pyridyl**urea**
inhibitor" (bmr26598) — word-boundary matching readmits exactly those two entries
(+2 tolerant rows, +2 moderate, +1 strict) — and `hfip`, where all 14 corpus
components containing it are genuine HFIP so the boundary costs nothing, but a
four-letter acronym is precisely the token class where a substring match goes
wrong. The rest (guanidinium, TFE, spelled-out HFIP, DMSO) stay substrings: `guanidin`
must reach `guanidinium`, `TFE` must reach `TFE-d2`.

**HFIP was added at tolerant and above.** It is a *stronger* helix inducer than TFE
(Hirota, Mizuno & Goto 1998, JMB **275**:365); 22 entries deposit it and not one
below 25 % v/v, so six strict rows were being admitted at 25–40 % HFIP while 5 %
TFE was excluded. Impact of the three tokens: −24 tolerant / −18 moderate / −7
strict rows, against one row each at tolerant and moderate for the `hexafluoro`
false positive that a coarser token would have cost.

**DMSO applies from tolerant, not from moderate.** Not because of the ~10 % v/v
threshold of Bhattacharjya & Balaram 1997 (Proteins **29**:492), but because 46 %
of the percent-unit DMSO components deposited corpus-wide (66/143) are ≥ 95 % v/v:
neat DMSO, referenced against DMSO-d6 rather than DSS, of which 23 rows were
shipping in the tolerant tier. It is applied **ungated** by concentration all the
same — only 16 tolerant rows sit below 5 % v/v, 11 of them already dropped as bound
complexes at dataset-build time, so a 5 % gate would buy back 4/2/1 rows for a much
more fragile rule.

`TFA` and `Potassium Pyrophosphate` were **removed** from the strict list: TFA's 57
percent-unit components have a median of 0.1 % (56/57 ≤ 0.2 %), i.e. it is an HPLC
counterion whose acidification pathway the pH filter already covers, and potassium
pyrophosphate is a buffer. Net data impact of both removals: +1 strict row.

Stabilising osmolytes (TMAO, glycerol) are **not** in the list — they do not take
the sample out of the aqueous regime the reference data describe. Detergents and
lipids are not in it either; they have their own class rule and filter,
`exclude-membrane-mimetic` (see "Condition rules (2026-11)").

Each filter can be set individually with the respective CLI option, which takes
precedence over `--filter-defaults`.

## Condition rules (2026-11)

Four rules added for the 2026-11 rebuild. They are four different kinds of
decision: pressure and membrane mimetics remove labels that describe a perturbed
ensemble, the ionic-strength cap is a stated convention, and the 273 K rule repairs
bad metadata. Each leaves a provenance column, so a chain that drops to a looser tier
stays identifiable, and every lost chain stays in the release at a looser tier. The
tier sizes these rules produce are not typed here: each release's `CHANGELOG.md`
states its tier counts beside those of the previous published version, and the
release chains each rule flags, computed by `trizod dataset finalize`.

### High pressure — `max-pressure-bar` (tolerant, moderate, strict: 400 bar)

A chain is excluded if the sample condition list its shift table references records a
pressure **≥ 400 bar** (`pressure_bar`, after unit conversion); a pressure that is not
recorded is taken as ambient and passes. Kilobar pressure populates lower-volume,
partially unfolded states (Akasaka 2003; ubiquitin at 2,500 bar, bmr52344, scores G 0.68
against 0.12 at ambient), so the labels describe a deliberately perturbed ensemble; 400
bar already moves random-coil N/HN by ~0.24–0.30 σ (Koehler et al. 2012). The deposits
are bimodal (≈1 bar, or 2,000–2,500 bar), so any cut between ~10 and 500 bar selects the
same chains. Applied from tolerant up, like the perturbing cosolvents, on the same
"non-ambient ensemble" logic. One unit repair: a value of 900–1,100 deposited as `bar`
is read as hPa (bmr25704, "1013 bar"). Column: `pressure_bar` (the release has no
separate flag since v0.4.1: filter on `pressure_bar >= 400`).

### Membrane mimetics — `exclude-membrane-mimetic` (moderate, strict)

A chain's sample — the `_Sample` frames its shift table references, or every sample of
the entry if it references none (the same resolution as the cosolvent filter) — is a
membrane mimetic if any non-polymer `_Sample_component` is

- **(a) a bilayer lipid or assembly, at any concentration**: diacyl/ether PC, PG, PE,
  PS or PA with chains ≥ C10 (acronyms such as DMPC/POPC/DPhPC, the IUPAC
  `…glycero-3-phospho…` names, `14:0 PC`), cardiolipin, lipid extracts/asolectin,
  bicelles, nanodiscs/MSP, liposomes/vesicles, amphipols, lipopolysaccharide (LPS);
- **(b) a dedicated micelle former, at any concentration**: SDS; alkylphosphocholines
  (DPC incl. the deposited misspellings, FC-10/12/14/16); lysophospholipids (LMPG, LPPG,
  lyso-PC); short-chain phospholipids (DHPC 06:0, 07:0, 08:0); LDAO; lauroyl sarcosine;
  CnEm; DTAC/CTAB; a component named "micelles";
- **(c) an additive-class detergent at or above its CMC in water, or with no
  convertible concentration** (CMC table below). Digitonin counts whenever present.

**Exception:** a CnEm component is not counted when its sample also holds an n-alkanol
or is of `_Sample.Type` "liquid crystal" without phospholipid — the CnEm/n-alkanol RDC
alignment media (31134 C12E5/hexanol, 25324 C8E5/octanol). Bile-acid ligands
(cholate, glycochenodeoxycholate), acyl-CoA, lysozyme and lipid II are never matched;
a mixture deposited as one name ("DMPC/DHPC", "DMPC+CHAPS", "DMPC:DHPC") is classified
part by part. A `:` separates parts only between letters; between digits it is part of a
lipid name (`14:0 PC`).

Why three classes and not one CMC test: CMCs span three orders of magnitude, sub-CMC
SDS already induces helix in disordered chains, and a CMC test on a classic mimetic
turns a deposition unit error into a false "aqueous" label (bmr21013, titled "DPC
micelle bound RI23", lists DPC at "10 µM"). The additive class exists for soluble
proteins solubilised by a little CHAPS/CHAPSO/octyl glucoside/Triton (NALP1 PYD with
1 mM CHAPS, 16670). Micelle- or bilayer-induced order is a mislabelled positive, the
failure mode the cosolvent filter removes for TFE; removing it barely moves the class
balance (usable disorder share at G > 0.40: moderate 15.94 → 15.98 %, strict 12.53 →
12.58 %). The removed chains stay in tolerant.

Concentrations come from `_Sample_component.Concentration_val` / `_units`: M, mM and
µM convert directly; %, mg/mL and µg/mL through the molar mass. Amounts (mg, µmol),
bare ratios (w/w, eq) or no value count as "no convertible concentration". Only class
(c) is ever converted.

| additive (c) | CMC in water (mM) | MW (g/mol) |
| :----------- | ----------------: | ---------: |
| CHAPS        | 8                 | 614.9      |
| CHAPSO       | 8 (taken = CHAPS) | 630.9      |
| octyl glucoside (OG) | 18        | 292.4      |
| octyl maltoside (OM) | 19.5      | 454.5      |
| decyl maltoside (DM) | 1.8       | 482.6      |
| dodecyl maltoside (DDM) | 0.17   | 510.6      |
| Triton X-100 | 0.24              | 625        |
| Tween-20     | 0.06              | 1228       |
| digitonin    | — (always counts) | 1229       |

Water CMCs are upper bounds for ionic detergents (they fall in salt). For reference, the
(b) micelle formers' CMCs in water in the class table (not used by the rule): FC-16 0.013,
FC-14 0.12, LPPG 0.60, LDAO 1.0, DH7PC 1.4, DPC 1.5, LMPG 3.0, SDS 8.2, FC-10 11, DHPC
15 mM. In buffer LPPG and LMPG lie at 0.018 and 0.16 mM (Stafford et al. 1989,
[doi:10.1021/bi00438a031](https://doi.org/10.1021/bi00438a031)). Columns:
`membrane_mimetic_sample` (the verdict) and `membrane_mimetic` (every class recognised,
counted or not).

#### Which components and sample fields are read (release audit C8, 2026-11-17)

The first version read only components **without** an `_Sample_component.Entity_ID`,
so a detergent deposited as its own non-polymer entity (DPC as entity 2 in 16853, CHAPS
in 26756) or linked by mistake to the protein entity ("DPC", 200 mM, Entity_ID 1 in
26040) was never classified: 118 moderate/strict chains slipped past, 5 of them TriZOD
test chains. Now:

- **Non-polymer entity.** A component linked to an entity whose `_Entity.Type` is not
  `polymer` is classified by the whole class table, like an unlinked one.
- **Linked to a polymer.** Such a component is normally the studied protein, named as
  the depositor liked, so it counts only when its name holds an **explicit** mimetic
  token (`EXPLICIT_MIMETIC`): micelle, bicelle, nanodisc, liposome, *membrane scaffold
  protein*, SDS, DPC, DHPC, LPPG, LMPG, LDAO, dodecylphosphocholine, dodecyl sulfate, a
  phospholipid acronym (DMPC, POPC, DOPS …), LPS or a nanodisc scaffold (MSP1D1, MSP1E3D1,
  MSPdH5, MSP2N2). Acronyms must not touch another letter or digit, so the protein
  names that contain a class pattern do not count: merozoite surface proteins
  ("MSP1-19", "MSP2"), Sds3 ("Sds3 CTD"), lipid-transfer and lipid-binding proteins,
  VAP-A ("vesicle-associated membrane protein-associated protein-A"), DPCD, the
  dehaloperoxidase construct "DHPCN", Drosophila "Dm EDC3", Salmonella "SopE2". A bare
  "MSP" (scaffold protein or merozoite antigen) does not count either. An `Entity_ID`
  that names no entity is judged the same way. Lipid-transfer/-binding proteins and
  VAP-A are also excluded by name when deposited without an `Entity_ID`.
- **Sample-level fallback.** A sample is also a mimetic when its `_Sample.Type` names
  one (micelle(s), bicelle/bi-cell, liposome/proteoliposome, membrane, oriented
  membrane film, nanodisc; **not** "reverse micelle", which encapsulates a soluble
  protein in a water pool and labels two PEG/hexanol alignment media, nor "liquid
  crystal") or when `_Sample.Details`, `_Sample.Solvent_system` or `_Sample.Name` holds
  an explicit mimetic token that is not negated: "in DPC micelles" (11049), solvent
  system "SDS" (15853), "Ost4 reconstituted in POPC and POPE" (52090). A token is
  negated by "absence of", "without", "free of", "no" or "not containing" before it,
  with up to three words between but no `,` `;` `:` `.` or bracket and no word that
  opens another phrase ("in", "with", "and" …): "without salt, 50 mM SDS" and "free of
  NaCl in DPC micelles" still count. A number may stand only right after the negation
  ("absence of 50 mM SDS" is negated); after another word it opens the next phrase, so
  "without salt 50 mM SDS" and "no detergent 100 mM DPC" still count. It is also
  negated by "-free" or " free" just after it ("SDS-free", "SDS free buffer").
  "SDS-PAGE" names the gel and is no evidence.
- **Alignment samples.** A sample whose every experiment is anisotropic, next to one
  that is not, is an RDC alignment sample. When the chain's shift table also cites
  another sample, the alignment sample is **not** judged at all, neither by its
  components nor by the fallback: it describes the alignment medium, not the medium the
  shifts were measured in (30410's bicelle samples serve only the IPAP-HSQC; the shifts
  were assigned in the isotropic sample). A chain that cites only alignment samples is
  judged by them: 19867's shift lists cite only the PISEMA of its oriented POPC/POPG
  film. When every experiment of the entry is marked anisotropic (34738) no sample is
  set apart. Entries deposited without `_Experiment.Sample_state` cannot mark an
  alignment sample, so a bicelle sample beside the aqueous ones still flags a shift
  table that cites no sample. The reviewed cases are `aqueous` overrides (below): 4577
  and 5396; 5813, whose sample is typed "bicell_solution" with no lipid deposited; and
  4831, whose shift list cites the aqueous sample 1, the only 13C-labelled one, and the
  [U-15N] bicelle sample 2 of its RDC list.
- **Reviewed entries.** Titles are never matched automatically. Entries the rule cannot
  see were reviewed against the raw NMR-STAR files of the 2026-11-11 snapshot: the
  mimetic named only outside the sample (title, assembly name, entry details,
  sample-condition details, citation, keywords); a detergent outside the class table;
  or an integral membrane protein measured by solution NMR whose deposition names no
  mimetic (class `unnamed mimetic`, marked probable). The genuine ones are listed, with
  the class and the quoted evidence, in `trizod/dataset/data/membrane_overrides.tsv`, by
  entry or, where the entry also holds a shift list without the mimetic, by chain
  (`6857_3_1_1`). Two-state entries whose chain was measured in buffer (16514, 19253,
  6068, 7233, …) are not listed; the file header names every entry reviewed and rejected.
  The same file lists reviewed false positives under class `aqueous`, which clears the
  verdict and keeps the recognised labels in `membrane_mimetic`.

When these fields were added, on the 2026-11-17 build, 119 moderate chains (19 of them
strict) became membrane samples, among them 5 chains of the test set of that time
(18817, 19941, 30170, 30761, 30834), which are not in the pinned list.

**Known limits.** A mimetic named only in free text the rule does not read (a citation,
a bare "detergent"), or only in a title not yet reviewed (titles of tolerant and
unfiltered chains were not reviewed); a bare "MSP" linked to a polymer (30639). Known
false positive: 34151 (C12E5 in sample 4, which serves an isotropic and an anisotropic
IPAP-HSQC, without an n-alkanol).

### Ionic strength — strict `ionic-strength-range` [0, 0.5] M

Strict now caps the ionic strength at 0.5 M (was 3 M); moderate (≤ 5 M) and tolerant
(≤ 7 M, inert) are unchanged, and deposited values are used as they are, except a 0
deposited without a unit ("Not defined"): that is the deposition form's placeholder and
is read as not deposited (0.1 M where the tier imputes). Values below 1 mM deposited in
mM are kept as deposited and listed in `known_issues.tsv` where the sample components
contradict them. This is a
**convention, not a correction**: POTENCI's only ionic-strength term is a
Debye–Hückel screening of the side-chain charges, and same-sequence replicates at
0.5–5 M show no G-score difference from low-salt ones. The cap keeps the
highest-confidence tier in the dilute-buffer regime where that treatment is physically
reasonable. It also removes halophilic proteins at their native salt (bmr34844,
34695) and chains whose deposited ionic strength contradicts their own components
(bmr5365: 1.5 M for 25 mM phosphate + 100 mM NaCl).

### 273 K placeholder (all tiers; strict exclusion follows)

A temperature row whose raw deposited value is exactly `273` or `273.0` (unit K or
none; **not** 273.15 or 273.65) is read as **not deposited**, in every entry — unless
the entry's own text states 0 °C: `273 K` or `0 °C`/`0oC`/`0 degC` in the
`_Sample_condition_list` name, framecode or details, `_Experiment_list.Details`,
`_Entry.Details` or `_Sample.Details`. Exactly 273 K appears in 12.9 % of the ADIT-NMR
entries submitted from July 2010 to mid-2020 against 0.6 % of all others, and for 237
of 247 checkable entries the co-deposited PDB entry gives another temperature (mostly
298 K). Like any missing temperature, strict (`default-conditions` off) then excludes
the chain and the other tiers score it at the default 298 K — a 25 K error moves
POTENCI predictions by ~0.76 σ on average, so 411 moderate chains are **re-scored**,
not just strict membership changed. Column: `temperature_placeholder` (the temperature
is imputed). The rule lives in `SampleConditions.get_temperature()`, so it changes
`bmrb_parser_version()` and forces a re-parse and re-score.

## Measured Impact

The table below is a dated measurement on the pre-filter frame of 2026-08. It predates the
2026-10 cosolvent and keyword changes and the 2026-11 condition rules and is not the tier
sizes of any release, which each release's `CHANGELOG.md` states. How the released records
of the 2026-08 build moved against v0.3.0 is in
[dataset-construction.md](dataset/dataset-construction.md) §1.

It is the `Pre-computation filtering results` block that `print_filter_losses()` prints,
for all four tiers of the defaults of that time. The frame is **17,843 candidate rows over
15,885 entries** — one row per `(shift table, entity assembly, entity)`, before scoring.
Each cell is `filtered (unique)`:

- **filtered** — rows in the whole frame that this criterion rejects, *regardless of
  whether anything else also rejects them*. Criteria overlap heavily, so these do not sum.
- **unique** — rows that **only** this criterion rejects. The report of that time did not
  count the missing-value gate as a criterion, so a row that also lacked a required value
  counted as unique, and a row whose method could not be judged was in no row. The
  `unique` values below are therefore upper bounds on the rows a tier gains when the
  criterion is dropped. Since v0.4.3 the report lists the gate as `missing values`,
  counts it against every other criterion, and counts a criterion it cannot judge as a
  rejection, so `unique` is that gain.

| criterion                       | unfiltered  | tolerant    | moderate      | strict        |
| :------------------------------ | :---------- | :---------- | :------------ | :------------ |
| method (sub-)type               | 0 (0)       | 453 (351)   | 453 (189)     | 461 (49)      |
| temperature                     | 0 (0)       | 111 (31)    | 243 (78)      | 711 (127)     |
| ionic strength                  | 0 (0)       | 0 (0)       | 30 (20)       | 6,812 (1,807) |
| pH                              | 0 (0)       | 74 (59)     | 1,088 (636)   | 4,813 (908)   |
| peptide length                  | 39 (8)      | 39 (3)      | 309 (33)      | 819 (10)      |
| bb shift types                  | 649 (0)     | 956 (96)    | 2,365 (788)   | 5,014 (446)   |
| bb shift positions              | 968 (299)   | 968 (85)    | 1,452 (0)     | 1,883 (0)     |
| bb shift fraction               | 0 (0)       | 0 (0)       | 2,241 (388)   | 3,439 (609)   |
| non-canonical fraction          | 0 (0)       | 0 (0)       | 0 (0)         | 3 (1)         |
| X fraction                      | 0 (0)       | 543 (228)   | 1,222 (490)   | 1,886 (129)   |
| **physical state**              | —           | 180 (39)    | 221 (12)      | 229 (4)       |
| paramagnetic                    | —           | 173 (140)   | 173 (106)     | 173 (27)      |
| keyword `denatur`               | —           | 93 (15)     | 93 (6)        | 93 (3)        |
| keyword `unfold`                | —           | —           | 96 (40)       | 96 (13)       |
| keyword `misfold`               | —           | —           | 8 (8)         | 8 (0)         |
| keyword `bound` (whole word)    | —           | —           | —             | 1,151 (375)   |
| keyword `in complex with`       | —           | —           | —             | 880 (338)     |
| keyword `complexed with`        | —           | —           | —             | 173 (58)      |
| cosolvent `guanidin`            | —           | 19 (2)      | 19 (2)        | 19 (2)        |
| cosolvent `GdmCl`               | —           | 3 (0)       | 3 (0)         | 3 (0)         |
| cosolvent `Gdn-Hcl`             | —           | 2 (0)       | 2 (0)         | 2 (0)         |
| cosolvent `urea`                | —           | 133 (28)    | 133 (19)      | 133 (9)       |
| cosolvent `TFE`                 | —           | 175 (168)   | 175 (98)      | 175 (12)      |
| cosolvent `trifluoroethanol`    | —           | 75 (69)     | 75 (42)       | 75 (9)        |
| cosolvent `DMSO`                | —           | —           | 130 (67)      | 130 (14)      |
| missing required values         | 30          | 30          | 30            | 6,895         |
| **rows passing the pre-filter** | **16,867**  | **15,409**  | **12,246**    | **5,442**     |

A dash means the criterion is not configured at that tier. `filtered` is identical across
tiers for the keyword and cosolvent rows because the underlying boolean column is
tier-independent — only `unique`, the marginal cost, is tier-specific.

**These per-cosolvent rows predate the HFIP tokens, the move of DMSO to the
tolerant tier, the 2026-10 alcohol tokens, the Solvent_system/Details search and
the keyword negation**, so they show `DMSO` as moderate-and-above, count only
`_Sample_component` hits, and carry no HFIP, alcohol or spelled-out-DMSO rows at
all. Treat them as a lower bound on the family; the per-token impact of the additions is
quoted under "The cosolvent token list" above. The strict ionic-strength row is for the
former 3 M cap.

Two reading notes:

- The pre-filter is not the release. Scoring and the offset post-filter reduce these
  further: in that run 16,867 → 16,851 at unfiltered, and 5,442 → 4,113 at strict, where
  `--max-offset 2` is the dominant additional loss.
- `missing required values` jumps to 6,895 at strict only because strict drops the `""`
  whitelist sentinel, so a row with no method subtype is no longer treated as having
  complete metadata. The `--method-fallback require-solution` re-admission is applied
  before this count, which is why the strict method criterion itself rejects only 461.

The single largest strict-only cost was the **ionic-strength window** (1,807 rows removed
by no other criterion), followed by **pH** (908) and the **backbone-shift-fraction** minimum
(609). These are upper bounds: the 6,895 strict rows with a missing value overlap them,
and the overlap was not measured.

## Annotation Columns

The scoring pipeline emits these on **every** row at **every** tier. `physical_state`
(via `physical-state-blacklist`, with `cosolvent_evidence` for the ambiguous states),
`sample_state_evidence` (`method-fallback`), `pressure_bar` (`max-pressure-bar`) and
`membrane_mimetic_sample` (`exclude-membrane-mimetic`) feed filters; the rest never
remove anything.

| column                  | meaning                                                                                                      |
| :---------------------- | :------------------------------------------------------------------------------------------------------------ |
| `physical_state`        | `_Entity_assembly.Physical_state` for this row's entity assembly, verbatim (lower-cased, stripped), or null   |
| `cosolvent_evidence`    | bool — does the entry independently name a perturbing cosolvent (in its title/details, assembly/entity text, or the referenced samples' name, details, solvent system and components)? Gates the four ambiguous physical states; see "Physical state". Called `denaturant_evidence` before 2026-08; reads the alcohols, the organic solvents and `_Sample.Solvent_system` since 2026-10 and 2026-11, and "dimethyl sulfoxide" / "dimethylsulfoxide" since v0.4.3 |
| `pressure_bar`          | float — sample pressure in bar from the scored shift table's own condition list (as `pH`/`temperature`), converted from the deposited unit (bar, atm, Pa, hPa, kPa, MPa, mbar, mmHg, Torr, psi; `ambient` = 1 atm; 900–1,100 deposited as `bar` read as hPa). Null when not recorded or the unit is missing/unknown — never a default (the 89 condition lists depositing `1 Pa` read 1e-5 bar). Read by `max-pressure-bar`; the Parquet has no separate flag since v0.4.1 (filter on `pressure_bar >= 400`) |
| `sample_state_evidence` | `solution` / `solid` / `unknown` — see "Undeclared experimental method"                                       |
| `membrane_mimetic`      | every membrane-mimetic class recognised in the chain's samples (`phospholipid`, `bicelle`, `SDS`, `DPC`, `DHPC`, `CHAPS`, `DDM`, …), `;`-joined in class-table order, or null — counted or not, so a sub-CMC CHAPS is still named and an SDS micelle stays distinguishable from DDM solubilisation |
| `membrane_mimetic_sample` | bool — the class rule's verdict (see "Condition rules"); read by `exclude-membrane-mimetic` |
| `temperature_placeholder` | bool — the deposited temperature was the 273 K placeholder and was read as not deposited: `temperature` is the 298 K default (or NaN at strict) |

### Membrane mimetics: from annotation to filter

Until 2026-11 the column was a substring match on `SDS, DPC, dodecyl, LPPG, LMPG, DHPC,
DMPC, POPC, bicelle, micelle, Triton, CHAPS, octyl, maltoside, digitonin, nanodisc` and
filtered nothing, on the argument that the records it would remove are ordered, so
filtering would be a one-sided deletion of ordered examples. The removal is one-sided
because the bias is: medium-induced order is a mislabelled positive. The substring
list also failed on recall (IUPAC lipid names, LDAO, Fos-choline, lauroyl sarcosine)
and flagged sub-CMC additives and alignment media. The class rule and the
`exclude-membrane-mimetic` filter (moderate, strict) replace it — see "Condition rules
(2026-11)". Users who want the detergent-containing chains back can take them from
tolerant, where `membrane_mimetic_sample` marks them.

### Assembly-composition columns

These come from `trizod dataset build` (`trizod/dataset/composition.py`), not from the
scoring pre-filter, and reach the release Parquet (`n_entity_assembly_rows` only until
v0.4.0). They are annotation except for `is_bound`, which drives bound-complex removal at
build time.

| column                                          | meaning                                                                              |
| :---------------------------------------------- | :------------------------------------------------------------------------------------ |
| `n_entities`, `multi_protein_assembly`          | distinct entities of the entry, and whether an assembly holds more than one distinct entity other than water — protein or not |
| `n_entity_assembly_rows`                        | raw count of the entry's `_Entity_assembly` rows — no interpretation                  |
| `n_copies`                                      | conservative copy count (a lower bound), in priority order: the largest `Magnetic_equivalence_group_code` group when every row has a code and a group holds at least two rows, where rows of one group named as different conformers count as one copy; else 1 if the rows span more than one `Physical_state` (alternative states, not copies); else, when a row NAME holds a conformer word (cis, trans, major, minor, folded, unfolded, conformer, conformation, isomer, rotamer; "form" only with a label, as in "form A") or the Details hold a conformer noun, the rows of each conformer are its copies and the largest count is taken (rows that differ only by a copy label such as "chain 1" are copies of one conformer); else the raw row count |
| `has_conformational_isomer`                     | the deposited `_Entity_assembly.Conformational_isomer` tag is `yes`. Reported, but deliberately **not** a demotion trigger for `n_copies` on its own — genuine oligomers (bmr7091 GroES heptamer, bmr53193 PF4 tetramer) set it too |
| `has_metal`, `has_metal_ion`, `has_metal_cofactor`, `metal_comp_ids` | metal content, derived from `_Chem_comp.Formula` via `_Entity.Nonpolymer_comp_ID`. A bare metal formula is an *ion*; a metal-bearing compound (HEM, FES, SF4, …) is a *cofactor* |
| `has_non_polymer`, `has_other_ligand`, `ligand_comp_ids`, `ligand_names` | non-polymer content and its PDB chem-comp identities                                   |
| `has_nucleic`                                   | DNA, RNA **or** the `polydeoxyribonucleotide/polyribonucleotide hybrid` polymer type   |
| `has_water`                                     | a `water` entity is present. Water is **excluded** from the assembly member set: three protein-only depositions (25640, 34125, 34240) were previously discarded from every tier because a WATER entity made them look bound |
| `is_bound`                                      | the build-time verdict that drives bound-complex removal                               |
