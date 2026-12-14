# G-score threshold calibration

These scripts fit the G-score cuts (0.15 / 0.35 / 0.70) that a release records in
its table metadata. The protocol is in the module docstring of
`framework/compute.py`; this page gathers the rules behind each step, with the
numbers the code uses.

Run order:

1. `xray/01_map_and_label.py` and `hetnoe/01_extract.py` → `02_join.py` →
   `03_select.py`, once per release. Their outputs are the dated label runs
   `XRAY_LABELS` and `HETNOE_LABELS` of `trizod/dataset/release_info.py`.
2. `framework/compute.py`, on the build being released.
   `scripts/build_dataset.sh` runs it as its calibration step.
3. `disprot_tiers.py`, the agreement per tier, after `compute.py`.

The label runs read one build (`LABEL_RELEASE` in `_common.py`; for v0.4.3 the
build of 11 November 2026). `compute.py` joins their residues to the build it
calibrates by chain ID and identical sequence, and takes G and k from that
build.

## Fit chains

`framework/inputs.py` (`base_filter`, `define_set`) takes the chains whose
score tier is `--tier` or stricter (default `strict`) and keeps those that are:

- unbound (`is_bound` false);
- not in a denatured, unfolded, partially denatured or partially unfolded
  `physical_state` (a rule of its own, with or without a cosolvent);
- without cosolvent evidence (`cosolvent_evidence` not true; missing counts as
  false);
- in solution (`sample_state_evidence` = `solution`);
- scored (`n_scored` > 0);
- not in `trizod/dataset/data/excluded_chains.tsv`.

A membrane-mimetic filter is optional and off by default. The test splits are
held out; the fit uses the other chains of this set.

## References A and B: X-ray labels

`xray/01_map_and_label.py`. Its chain filter, the accessions and the
tie-break are described in
[`docs/dataset/dataset-construction.md`](../../../docs/dataset/dataset-construction.md#calibration-labels).
What it adds:

- **Downloads.** The script reads them from `<base>/downloads/` and never
  fetches them. `downloads/MANIFEST.json` records each with its URL, retrieval
  time and SHA-256: DisProt, the two SIFTS files (`pdb_chain_uniprot` and
  `uniprot_segments_observed`) and the wwPDB entry types. For v0.4.3 they were
  retrieved on 16 November 2026.
- **DisProt.** The script requests the current release without obsolete terms
  (`release=current`, `show_obsolete=false`). The release it names
  (`counts_mapping.json`, 2026_06 for v0.4.3) is the latest `released` tag of the
  regions in the file. A disorder region carries IDPO:0000002 (disorder) or
  one of its child terms, IDPO:0000003 and IDPO:0000004 (`DISPROT_POS`), and a
  region whose term is obsolete is dropped.
- **X-ray structures.** Every wwPDB entry whose method is diffraction and whose
  type is protein.
- **Alignment.** A letter outside the 20 amino acids becomes X before the
  alignment. Identity counts the identical pairs that are not X over all
  aligned pairs; coverage counts the identical scored residues over the chain's
  scored residues.
- **Reference A.** A residue of a DisProt disorder region is 1, and a residue
  observed in an X-ray structure outside such a region is 0. Only where
  DisProt's sequence equals UniProt's.
- **Reference B.** The construct is the UniProt range of each X-ray chain in
  SIFTS. A residue inside a construct and observed in no X-ray structure of the
  accession is 1; an observed residue is 0.

## Reference C: hetNOE labels

`hetnoe/01_extract.py` reads the 15N{1H} hetNOE lists of the BMRB snapshot.
It reads a temperature below 150 as °C.

`hetnoe/02_join.py` runs the quality checks in this order:

1. Keep the backbone N–H rows with a finite value.
2. Drop a list unless its median lies in [−1, 0.95] and at least 90 % of its
   values lie in [−2, 1.05] (bounds included).
3. Drop a list as an enhancement (I/I0 − 1, not the ratio I/I0) when all its
   values are ≤ 0.1, its median is negative and it states no value type.
4. Drop the single values outside [−2, 1.05].

It then joins each list to the release chains of the entity assembly and
entity its rows name, one chain per shift list. Of these, the chain whose
shift list has the lowest |ΔpH| / 0.5 + |ΔT| / 5 K wins (a missing value counts
as 0), and on a tie the first by shift-list ID. That shift list
must lie within 0.5 pH units and 5 K of the NOE list, or lack the value; if it
does not, the NOE list is not used, and no other shift list is tried. The
chain must pass the chain filter of the X-ray labels (`chains_filtered.parquet`),
and at least 90 % of the list's residue names must match its sequence. A
residue with more than one value in the list is dropped.

`hetnoe/03_select.py` keeps one list per chain: the one with the most
residues, then the one measured nearest 600 MHz (a list without a field sorts
last); a remaining tie keeps the list that sorts first by entry and list ID.

A residue is positive when its hetNOE is below 0.5, at every field strength.
A sensitivity check uses 0.6 above 610 MHz.

## The fit

`framework/thrlib.py`, per reference:

1. Bin G in steps of 0.01. Fit the isotonic regression of P(positive | G) on
   the occupied bins, weighted by their residue counts (PAV).
2. Each isotonic block gets its log likelihood ratio: its odds over the
   reference's class odds, with 0.5 added to each count (Haldane). A running
   maximum then makes the values non-decreasing in G.
3. Interpolate log LR linearly between the block midpoints and hold it
   constant beyond the first and the last. A block is a run of equal values
   after the running maximum, and its midpoint lies halfway between the centres
   of its first and last occupied bins.
4. Evaluate on a grid of 0.001 in G (cell centres). The three references are
   pooled and the prevalence estimated as in the docstring of `compute.py`.
5. Each cut is the lower edge of the first grid cell at which the posterior
   reaches 0.10, 0.50 or 0.90.

The 95 % intervals come from a cluster bootstrap (`--nboot` 1000, `--seed`
20261116). A chain's cluster is its `cluster_repr`. A chain without one takes
that of a `train` or `redundant` chain with its sequence, or else shares one
cluster with the other such chains of its sequence. Each resample draws the
clusters jointly for references A, B and C and for the prevalence; resample 0
is the full data.

## Agreement per tier

`disprot_tiers.py` computes the AUC of G and of −Z per tier on reference A:

- The AUC of G uses the counts of reference-A residues in bins of 0.01 in G;
  ties within a bin count one half.
- The AUC of −Z uses exact ranks on the same residues.
- For their difference, the AUC of G also uses exact ranks.

Its intervals use the framework's joint bootstrap. Its own `--seed` has the
same default as `compute.py` (20261116); it is not read from the framework
run.
