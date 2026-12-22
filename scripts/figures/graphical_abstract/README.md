# Graphical abstract

One overview image of the TriZOD paper for talks and as a one-picture summary: the
pipeline from BMRB entries to the release in six steps, then one application, the
per-residue disorder label (G-score), on real chains of the release. It is not one of the
paper's display items.

## Run

From the code checkout, with the `figures` extra and pyarrow:

```bash
uv run --extra figures --with pyarrow python \
    scripts/figures/graphical_abstract/make_graphical_abstract.py \
    --numbers <publication>/manuscript/numbers \
    --release <data>/release/trizod-dataset-v0.4.3 \
    --out-dir <dir>
```

- `--numbers`: the manuscript's number files (`numbers*.tex`, written by
  `scripts/manuscript/make_numbers.py`). Every count and value in the image is read from
  them and rounded as Fig. 1a rounds it (17,466 -> 17.5k); none is typed in the script.
  The run prints the macros it used.
- `--release`: the release folder; the G-score profiles come from `trizod_dataset.parquet`.
- `--cache-dir` (default `tmp/graphical_abstract`): the PDB file of the example ensemble
  (2MK5), downloaded once from RCSB.
- `--png-only`: the slide PNG only, for drafts.

## Outputs

| file | size | use |
|---|---|---|
| `trizod_graphical_abstract_slide.{pdf,svg,png}` | 338.7 x 190.5 mm (16:9), PNG 300 dpi | slides |
| `trizod_graphical_abstract_183mm.{pdf,svg,png}` | 183 mm wide, PNG 600 dpi | the same image at Nature's double-column width |
| `trizod_graphical_abstract_183mm_paper.{pdf,svg,png}` | 183 x 87 mm, PNG 600 dpi | without title, subtitle and footer, for a caption |

The image is laid out on the slide canvas in millimetres; the 183-mm versions scale it, so
the smallest text (9.5 pt on the slide) is 5.1 pt at 183 mm (5.3 pt in the paper variant).
The paper variant sets the headings smaller (7.2 pt at 183 mm).
Text stays text in the PDF (Arial, embedded) and SVG; the protein cartoon is rasterized at
600 dpi inside the vector files. The run reports any text that overlaps other text or
leaves its column.

## Content and choices

- Colours are the paper's entity colours (`scripts/figures/paper/style_paper.py`): the
  tier ramp, training bluish green, TriZOD397 blue circles, CheZOD117 vermillion
  triangles, removed items grey and hatched, LACS sky blue.
- The tiers are drawn as in Fig. 1a: one bar per tier, its length proportional to the
  tier's chain count.
- The G-score classes (ordered < 0.15, ambiguous, disordered >= 0.35, confidently
  disordered >= 0.70) use a slate-to-gold scheme, with a labelled colour bar beside both
  profile plots. The web app uses the same four classes in blue to red, but blue and red
  are the test-set colours here.
- The protein is drawn by `protein_render.py` from the backbone of the NMR ensemble that
  was deposited with the example chain (BMRB 19752, PDB 2MK5): the models are superposed
  on the ordered core, model 1 is drawn as a shaded cartoon, and eight more models are
  drawn as lines over the residues at or above the binary cut. Helices and strands come
  from the file's HELIX and SHEET records. No molecular viewer is needed.
- The bottom panels repeat paper results: the α-synuclein pair of Fig. 4d (free and on
  bicelles, same pH and temperature) and the replicate agreement by tier of Fig. 1c
  (unbound chains of the same sequence from different entries; 95 % CI and the number of
  replicate pairs per tier).
