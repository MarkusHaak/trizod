# TriZOD

Per-residue protein disorder scores from the NMR chemical shifts in the Biological
Magnetic Resonance Data Bank (BMRB), and the dataset built from them.

## What TriZOD is

TriZOD reads the backbone chemical shifts of each protein chain in a BMRB NMR-STAR file
and compares them with the random-coil shifts that
[POTENCI](https://github.com/protein-nmr/POTENCI) predicts for the chain's sequence and
sample conditions. It first corrects referencing errors: LACS offsets, then a residual
offset per atom type. From the deviations it computes two scores per residue:

- the CheZOD **Z-score**, as in the CheZOD program: higher means more ordered;
- the TriZOD **G-score**, from 0 (ordered) to 1 (random coil, disordered), whose mean
  hardly depends on the number of shifts available.

Four filter tiers (`unfiltered`, `tolerant`, `moderate`, `strict`) decide which entries
are scored. The documentation explains each step:

- [docs/pipeline.md](docs/pipeline.md): the scoring pipeline, step by step
- [docs/filtering.md](docs/filtering.md): the filters and their defaults per tier
- [docs/lacs.md](docs/lacs.md) and [docs/potenci.md](docs/potenci.md): re-referencing and random-coil prediction
- [docs/dataset/dataset-construction.md](docs/dataset/dataset-construction.md): how the released dataset is built

## Install and run

TriZOD needs Python 3.11 or newer. Install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/MarkusHaak/trizod.git
cd trizod
uv sync
```

Score a directory of BMRB NMR-STAR files (`bmr<id>_3.str`, in the directory itself or one
level down, as in `bmr<id>/bmr<id>_3.str`):

```bash
uv run trizod --input-dir <bmrb dir> --filter-defaults strict --output-format json --output-prefix scores
```

This writes `scores.json`, one JSON record per chain that passes the filters, and prints
how many chains each filter removed. The main options:

| Option | Default | What it sets |
|---|---|---|
| `--input-dir`, `-d` | `.` | Directory with the `.str` files |
| `--filter-defaults` | `tolerant` | Filter tier; each filter also has its own option that overrides the tier |
| `--output-format` | `csv` | `csv` (one line per residue) or `json` (one record per chain) |
| `--output-prefix` | `./trizod_dataset` | Output path without the extension |
| `--rereference-mode` | `both` | `both`, `lacs`, `potenci-only` or `none` ([docs/pipeline.md](docs/pipeline.md#re-referencing-modes)) |
| `--emit-str` | off | Directory for one re-referenced NMR-STAR file per scored chain |
| `--cache-dir` | `./tmp` | Caches that make a re-run fast |
| `--processes` | `8` | Worker processes |

`uv run trizod --help` lists every option. `uv run trizod dataset --help` lists the steps
that build the released dataset, and [scripts/build_dataset.sh](scripts/build_dataset.sh)
runs them end to end from one commit. The dataset build also needs
[MMseqs2](https://github.com/soedinglab/MMseqs2) on `PATH`; the releases are built with
version 18-8cc5c.

## Dataset

The current release is v0.4.3 on Zenodo:
[10.5281/zenodo.24784439](https://doi.org/10.5281/zenodo.24784439). The concept DOI
[10.5281/zenodo.21309963](https://doi.org/10.5281/zenodo.21309963) always resolves to the
latest version. Earlier versions (v0.2.0 to v0.4.2) are on the same Zenodo record, and
their DOIs are in [CITATION.cff](CITATION.cff). The dataset from before the Zenodo
releases is on figshare: [10.6084/m9.figshare.25792035](https://www.doi.org/10.6084/m9.figshare.25792035).

The release has two Parquet tables: `trizod_dataset.parquet` (one row per chain: G-scores,
sample conditions, tiers, split) and `trizod_shifts.parquet` (every assigned shift, raw and
re-referenced). The four tiers are nested. The test sets, the TriZOD test
set (TriZOD397) and CheZOD117, are rows of the chain table (column `split`). Training chains are
separated from the test sets at 30 % identity over 80 % of either chain, searched in both
directions. Each release also carries a column dictionary, a datasheet, a `CHANGELOG.md`
(rendered from [docs/dataset/CHANGELOG.md](docs/dataset/CHANGELOG.md)),
`known_issues.tsv` and an archive of the build record.

## Tests

```bash
uv sync --group dev
uv run --with pyarrow python -m pytest tests/
uv run ruff check trizod/ tests/ scripts/ && uv run ruff format --check trizod/ tests/ scripts/
```

Keep `python -m`: a bare `pytest` can skip the Parquet tests silently. Tests that need
data read `TRIZOD_DATA_ROOT` (a checkout holding `data/`) and `TRIZOD_BMRB_DIR` (the BMRB
snapshot), and are skipped without them. The full-dataset regression runs only with
`-m slow` and `TRIZOD_REGRESSION_BUILD=<build under data/interim>`; it re-scores a seeded
subset of that build and compares every field with its `scores.json`.

## Citation and licences

Cite the dataset with the DOI of the version you used. [CITATION.cff](CITATION.cff) lists
the authors and every version DOI. The data are licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), the code is MIT
([LICENSE](LICENSE)). The data derive from BMRB entries; please also acknowledge the
[BMRB](https://bmrb.io).
