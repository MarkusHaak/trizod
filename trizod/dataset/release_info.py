"""Release identity of the TriZOD dataset: version, licences, test-set name,
the G-score cuts and the provenance blocks every release file repeats.

One module, so the Parquet metadata (``scripts/build_parquet_dataset.py``), the
UdonPred view (:mod:`trizod.dataset.export_jsonl`), the deploy FASTA summary
(:mod:`trizod.dataset.deploy_fasta`) and the assembled deposit
(:mod:`trizod.dataset.finalize`) state the same values (release audit
2026-11-17, checks D14, F32, G36 and G38). ``tests/test_release_docs.py``
checks that ``CITATION.cff``, ``.zenodo.json``, ``pyproject.toml`` and the
documentation templates agree with it.

The cuts are metadata, never label columns: the continuous G-score
(``gscores``) is the label, and a recalibration must not change the data.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from trizod import paths
from trizod.provenance import file_sha256 as sha256_file

#: Dataset release version (semantic versioning of the Zenodo deposit).
DATASET_VERSION = "0.4.3"
#: The previous Zenodo version, the CHANGELOG's baseline.
PREVIOUS_VERSION = "0.4.2"
PREVIOUS_VERSION_DATE = "2026-12-01"
#: Concept DOI of the Zenodo record (all versions).
CONCEPT_DOI = "10.5281/zenodo.21309963"
REPOSITORY = "https://github.com/MarkusHaak/trizod"

#: The TriZOD test set: a fixed list of chains (the pin,
#: ``trizod/dataset/pinned/TriZOD_test_set.fasta``). It has no version of its
#: own: the dataset version identifies it, and :data:`TEST_SET_SINCE` is the
#: version since which the list is unchanged. It never shrinks silently: a chain
#: that no longer qualifies stops the build, and a change to the list is a new
#: pin, stated in the CHANGELOG of the dataset version that makes it
#: (``trizod.dataset.testset``). Its short name counts its chains, as
#: CheZOD117's does (:func:`testset_short_name`, ``TriZOD397``); the deposit
#: calls it "the TriZOD test set (TriZOD397)" (:func:`testset_label`).
TEST_SET_NAME = "TriZOD test set"
TEST_SET_SINCE = "0.4.3"
#: The test-set policy, as the Parquet metadata ``test_set`` states it.
TEST_SET_POLICY = (
    "a fixed list of chains: a pinned chain "
    "that no longer qualifies (it leaves the strict tier, meets the leakage "
    "criterion against CheZOD117, or nearly duplicates another test chain) stops "
    "the build, and a change to the list is stated in the CHANGELOG of the "
    "dataset version that makes it; the leakage targets are this test set and "
    "CheZOD117"
)

#: Licences: the data (every file of the deposit) and the code that builds it.
DATA_LICENSE = "CC-BY-4.0"
DATA_LICENSE_NAME = "CC BY 4.0"
DATA_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
CODE_LICENSE = "MIT"
#: BMRB asks users to acknowledge it; no BMRB licence is claimed or implied.
BMRB_ACKNOWLEDGEMENT = (
    "Derived from entries of the Biological Magnetic Resonance Data Bank "
    "(BMRB, https://bmrb.io); please acknowledge the BMRB when you use these "
    "data. No BMRB licence is claimed."
)
LICENSE_STATEMENT = (
    f"Data: {DATA_LICENSE_NAME} ({DATA_LICENSE_URL}). Code: {CODE_LICENSE} "
    f"({REPOSITORY}). {BMRB_ACKNOWLEDGEMENT}"
)

#: Where the column dictionary is.
COLUMN_DICTIONARY = (
    "columns.md in the release folder; generated from COLUMNS in "
    "scripts/build_parquet_dataset.py into docs/dataset/columns.md of the code "
    "repository"
)

#: Deposit layout. Zenodo has no folders: the two Parquets (the test set is the
#: rows ``split == "test_trizod"``) and the documents are top-level files, and
#: ``trizod dataset finalize`` packs the build record into one archive (the
#: folder name inside it).
PROVENANCE_DIR = "provenance"
PROVENANCE_ARCHIVE = f"trizod_provenance_v{DATASET_VERSION}.zip"

#: The release's dated inputs, relative to the data root (the checkout holding
#: data/), as scripts/build_dataset.sh, the threshold framework and the X-ray
#: label script default to them: the UniProt sequences of the chain-to-UniProt
#: mapping (release 2026_04, scripts/fetch_uniprot_sequences.py) and the
#: calibration labels of the fixed label scripts (xray/01_map_and_label.py,
#: hetnoe/03_select.py), all of 2 Dec 2026.
UNIPROT_SOURCE = Path("data/external/uniprot/2026-12-02")
XRAY_LABELS = Path("data/interim/threshold-calibration-2026-12-02/out/residues.parquet")
HETNOE_LABELS = Path(
    "data/interim/threshold-calibration-hetnoe-2026-12-02/out/"
    "noe_residues_primary.parquet"
)

# --------------------------------------------------------------------------- #
# G-score cuts
# --------------------------------------------------------------------------- #

#: The three cuts on the continuous G-score, loosest first.
ORDERED_CUT = 0.15
DISORDER_CUT = 0.35
CONFIDENT_DISORDER_CUT = 0.70
CUTS = (ORDERED_CUT, DISORDER_CUT, CONFIDENT_DISORDER_CUT)
#: The convention every cut follows.
CUT_RULE = (
    f"disordered iff G >= t; ordered iff G < {ORDERED_CUT:.2f}. Binary call: "
    f"disordered iff G >= {DISORDER_CUT:.2f}. Confidently disordered iff "
    f"G >= {CONFIDENT_DISORDER_CUT:.2f}"
)
#: The four zones the three cuts make, as (name, lower bound, upper bound):
#: lower bound inclusive, upper bound exclusive.
ZONES = (
    ("ordered", 0.0, ORDERED_CUT),
    ("indeterminate", ORDERED_CUT, DISORDER_CUT),
    ("disordered", DISORDER_CUT, CONFIDENT_DISORDER_CUT),
    ("confidently_disordered", CONFIDENT_DISORDER_CUT, None),
)
#: Posterior levels each cut was calibrated to (the smallest G at which the
#: posterior of disorder reaches the level at the calibration prevalence).
CUT_LEVELS = {ORDERED_CUT: 0.10, DISORDER_CUT: 0.50, CONFIDENT_DISORDER_CUT: 0.90}

#: The k >= 10 reliability note that goes with the cuts.
K_MIN_RELIABLE = 10
K_NOTE = (
    f"k (per residue) counts the backbone shifts behind a residue's score. "
    f"k >= {K_MIN_RELIABLE} is a conventional reliability cut, not a filter: "
    "replicate agreement rises gradually with k, and the binary call of a "
    f"residue with k < {K_MIN_RELIABLE} flips between replicate depositions "
    "more often. The release keeps every scored residue and ships k so the "
    "trainer can weight or filter"
)
LABEL_NOTE = (
    "The continuous G-score (gscores) is the label; the cuts are metadata and "
    "never appear as label columns, so a recalibration changes no data"
)


def cut_block() -> dict:
    """The cut block written into the Parquet metadata and every summary."""
    return {
        "values": list(CUTS),
        "ordered": f"G < {ORDERED_CUT:.2f}",
        "disordered": f"G >= {DISORDER_CUT:.2f}",
        "confidently_disordered": f"G >= {CONFIDENT_DISORDER_CUT:.2f}",
        "rule": CUT_RULE,
        "posterior_levels": {f"{c:.2f}": level for c, level in CUT_LEVELS.items()},
        "zones": [{"zone": name, "from": lo, "below": hi} for name, lo, hi in ZONES],
        "label": LABEL_NOTE,
        "k_note": K_NOTE,
    }


def cut_label(c: float) -> str:
    """A cut as every release file names it, two decimals (``"0.35"``)."""
    return f"{c:.2f}"


# --------------------------------------------------------------------------- #
# test set
# --------------------------------------------------------------------------- #


def testset_short_name(n_test: int) -> str:
    """The test set's short name, after its size as CheZOD117's: ``TriZOD397``.

    The paper names it the same way (``\\TriZODTest``); the paper figures take it
    from here (``scripts/figures/paper/style_paper.py``)."""
    return f"TriZOD{n_test}"


def testset_label(n_test: int) -> str:
    """The test-set label, e.g. ``TriZOD test set (TriZOD397)``."""
    return f"{TEST_SET_NAME} ({testset_short_name(n_test)})"


def testset_block(splits) -> dict:
    """The test-set identity from the Parquet's ``split`` column."""
    splits = list(splits)
    n_test = splits.count("test_trizod")
    return {
        "name": TEST_SET_NAME,
        "short_name": testset_short_name(n_test),
        "label": testset_label(n_test),
        "unchanged_since": TEST_SET_SINCE,
        "split": "test_trizod",
        "resampling_unit": "test_component",
        "n_chains": n_test,
        "chezod117_split": "test_chezod117",
        "n_chezod117": splits.count("test_chezod117"),
        "policy": TEST_SET_POLICY,
    }


# --------------------------------------------------------------------------- #
# provenance: code commit, BMRB snapshot, calibration
# --------------------------------------------------------------------------- #


def _git(repo, *args) -> str:
    """Standard output of ``git -C repo args``, stripped; a failing command
    raises."""
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def code_commit(repo=None, path: str | None = None) -> dict | None:
    """``{"commit": <full sha>, "dirty": bool}`` of the checkout ``repo``
    (default: this code repository); with ``path``, the last commit touching
    that path and whether it has uncommitted changes. None outside git."""
    if repo is None:
        repo = paths.repo_root()
    try:
        if path is None:
            commit = _git(repo, "rev-parse", "HEAD")
            dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
        else:
            commit = _git(repo, "log", "-1", "--format=%H", "--", path)
            dirty = _git(repo, "status", "--porcelain", "--", path)
    except (OSError, subprocess.CalledProcessError):
        return None
    if not commit:
        return None
    return {"commit": commit, "dirty": bool(dirty)}


#: What each recorded commit did. A release names three: the commit that scored
#: the entries (``trizod score``, all four tiers; the ``SCORED_BY.json`` stamp of
#: the scored tiers, copied into the bundle MANIFEST as ``scoring``), the one
#: that ran the dataset chain into the package bundle (the bundle's
#: ``pipeline_version``) and the one that built the Parquet and assembled the
#: deposit (``code_commit``, ``code.finalize``). A build from one commit
#: (``scripts/build_dataset.sh``) names the same commit three times.
SCORING_SCOPE = (
    "scored every BMRB entry of the snapshot (trizod score, all four tiers): "
    "the G-scores, Z-scores, masks, offsets and the tiers each chain passes "
    "come from it"
)
CHAIN_SCOPE = (
    "ran the dataset chain (trizod dataset build, test-set, redundancy, "
    "representatives, package) that wrote the package bundle the release is "
    "built from: bound-complex and exclusion screens, deduplication, the test "
    "set, leakage removal, clusters and representatives, and so the splits, "
    "come from it"
)


def _commit_block(pipeline_version: str | None, scope: str, repo=None) -> dict:
    """``{"commit", "dirty", "pipeline_version", "scope"}`` of a recorded
    ``trizod-<sha>[-dirty]`` label (or a bare commit): ``commit`` is the full
    SHA when ``repo`` knows it, else the label's SHA as written; ``dirty`` and
    ``commit`` are None without a label."""
    label = (pipeline_version or "").strip()
    short = label.removeprefix("trizod-")
    dirty = short.endswith("-dirty")
    short = short.removesuffix("-dirty")
    full = None
    if short:
        if repo is None:
            repo = paths.repo_root()
        try:
            full = _git(repo, "rev-parse", "--verify", "--quiet", f"{short}^{{commit}}")
        except (OSError, subprocess.CalledProcessError):
            full = None
    return {
        "commit": full or (short or None),
        "dirty": dirty if short else None,
        "pipeline_version": label or None,
        "scope": scope,
    }


def scoring_block(pipeline_version: str | None, repo=None) -> dict:
    """The commit that scored the entries, from a ``pipeline_version``
    (``trizod-<short sha>[-dirty]``) or an explicit commit: the full SHA when
    this checkout knows the commit, the label as recorded, and the scope
    (:data:`SCORING_SCOPE`, scoring only)."""
    return _commit_block(pipeline_version, SCORING_SCOPE, repo)


def chain_block(pipeline_version: str | None, repo=None) -> dict:
    """The commit that ran the dataset chain into the package bundle (the
    bundle's ``pipeline_version``), as :func:`scoring_block` with
    :data:`CHAIN_SCOPE`."""
    return _commit_block(pipeline_version, CHAIN_SCOPE, repo)


def same_commit(a: dict | None, b: dict | None) -> bool:
    """Whether two commit blocks name one commit: by full SHA when both
    resolved to one, else by the recorded label."""
    a, b = a or {}, b or {}
    ca, cb = a.get("commit"), b.get("commit")
    if ca and cb and len(ca) == len(cb) == 40:
        return ca == cb and bool(a.get("dirty")) == bool(b.get("dirty"))
    return (a.get("pipeline_version") or ca) == (b.get("pipeline_version") or cb)


def bundle_manifest(bundle) -> dict:
    """A package bundle's ``MANIFEST.json``, empty when it cannot be read."""
    try:
        return json.loads((Path(bundle) / "MANIFEST.json").read_text())
    except (OSError, ValueError):
        return {}


def bundle_pipeline_version(bundle) -> str | None:
    """``pipeline_version`` of a package bundle's ``MANIFEST.json``, or None:
    the commit that ran the dataset chain."""
    return bundle_manifest(bundle).get("pipeline_version")


def bundle_scoring_version(bundle_or_manifest) -> str | None:
    """``pipeline_version`` of the commit that scored the entries of a package
    bundle (a bundle folder or its parsed ``MANIFEST.json``): its ``scoring``
    block, copied from the scored tiers' ``SCORED_BY.json``
    (:mod:`trizod.dataset.scored`). None when the bundle records none (bundles
    before v0.4.3): the scoring commit is then not recorded, never assumed."""
    manifest = (
        bundle_or_manifest
        if isinstance(bundle_or_manifest, dict)
        else bundle_manifest(bundle_or_manifest)
    )
    return (manifest.get("scoring") or {}).get("pipeline_version")


def portable_path(path, roots=()) -> str | None:
    """``path`` without the machine it was built on: relative to the first of
    ``roots`` that contains it, else its file name. A root is a directory or a
    ``(directory, label)`` pair whose label prefixes the relative path (e.g.
    ``"<package bundle>/"``). None stays None; a relative path is returned
    unchanged."""
    if path is None:
        return None
    p = Path(str(path))
    if not p.is_absolute():
        return p.as_posix()
    for root in roots:
        root, label = root if isinstance(root, tuple) else (root, "")
        if root is None:
            continue
        try:
            rel = p.resolve().relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
        return label + rel
    return p.name


SNAPSHOT_MANIFEST = "BMRB_SNAPSHOT.json"
#: Keys of ``BMRB_SNAPSHOT.json`` copied into the snapshot block.
_SNAPSHOT_KEYS = (
    "retrieved",
    "retrieved_end",
    "n_entries",
    "entry_list_sha256",
    "source",
    "retries",
)


def snapshot_block(bmrb_dir) -> dict | None:
    """The BMRB snapshot the release was built from: its directory name and
    the identity its ``BMRB_SNAPSHOT.json`` records (retrieval window,
    n_entries, entry_list_sha256). None when there is no such file."""
    bmrb_dir = Path(bmrb_dir)
    meta_path = bmrb_dir / SNAPSHOT_MANIFEST
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError):
        return None
    block = {"name": bmrb_dir.resolve().name}
    block.update({k: meta[k] for k in _SNAPSHOT_KEYS if k in meta})
    return block


FRAMEWORK_PATH = "scripts/validation/threshold_calibration/framework"
RESULTS_JSON = "results.json"
#: The framework's per-bin likelihood-ratio curve (0.01 G bins), beside
#: results.json; its primary-estimator column is carried into the metadata so
#: the prevalence of any split can be estimated (``class_balance.em_prevalence``).
CURVES_CSV = "curves_bins.csv"
LR_BIN_WIDTH = 0.01
#: Calibration-set names of the framework's ``transport`` block that are
#: release splits (plus ``train_<tier>`` if a framework run provides them).
TRANSPORT_SPLITS = ("train", "test_trizod", "test_chezod117")


def _ci(triple) -> dict:
    """``[point, lo, hi]`` -> ``{"value", "ci95"}``."""
    return {"value": triple[0], "ci95": [triple[1], triple[2]]}


def read_calibration(path, framework_commit: dict | None = None) -> dict:
    """Summary of a threshold-framework run for the release metadata.

    ``path`` is the framework's output directory (or its ``results.json``).
    Records the calibration prevalence pi, the consensus likelihood ratio and
    posterior at each cut with their 95 % intervals, the estimated cuts, the
    prevalence of every release split the framework transported to, the
    replicate agreement below and above k = 10, the results.json SHA-256 and
    the framework commit (``framework_commit``, default: the last commit of
    :data:`FRAMEWORK_PATH` in this repository).
    """
    path = Path(path)
    results = path / RESULTS_JSON if path.is_dir() else path
    R = json.loads(results.read_text())
    settings = R["settings"]
    est = settings.get("primary_estimator", "interp")
    cons = R["calibration"]["estimators"][est]["consensus"]
    paper = [float(c) for c in settings["paper_values"]]
    if tuple(round(c, 4) for c in paper) != CUTS:
        raise ValueError(
            f"{results}: the framework calibrated cuts {paper}, the release "
            f"states {list(CUTS)}"
        )
    at_cuts = cons["at_paper_values"]
    lr = {cut_label(c): _ci(at_cuts[cut_label(c)]["LR"]) for c in CUTS}
    post = {cut_label(c): _ci(at_cuts[cut_label(c)]["posterior"]) for c in CUTS}
    check = R["calibration"].get("paper_check", {}).get(est, {})
    estimated = {
        cut_label(v["paper_value"]): {
            "posterior_level": v["level"],
            "estimate": v["estimate"],
            "ci95": v["CI"],
            "inside_ci": v["inside_CI"],
        }
        for v in check.values()
    }
    by_split = _prevalence_by_split(R)
    replicates = _replicates_by_k(R)
    if framework_commit is None:
        framework_commit = code_commit(path=FRAMEWORK_PATH)
    analysis = R.get("analysis_set", {})
    curve = read_lr_curve(results.parent / CURVES_CSV, est)
    return {
        "framework": FRAMEWORK_PATH,
        "framework_commit": framework_commit,
        "results_json": results.parent.name + "/" + results.name,
        "results_json_sha256": sha256_file(results),
        # repo-relative (or the file name), never this machine's absolute path
        "input_parquet": portable_path(
            R.get("inputs", {}).get("release"), _data_roots()
        ),
        "input_parquet_sha256": R.get("input_sha256", {}).get("release"),
        "rule": settings.get("rule"),
        "estimator": est,
        "reference_pool": "consensus",
        "reference_weights": settings.get("pools", {}).get("consensus"),
        "calibration_set": {
            "tier": settings.get("tier"),
            "chains": analysis.get("chains"),
            "fit_chains": analysis.get("fit_chains"),
            "held_out_chains": analysis.get("test_chains"),
            # fit chains near a test chain (the framework's Build.set_near_test);
            # the held-out comparison leaves them out
            "fit_chains_near_test": analysis.get("fit_chains_near_test"),
        },
        "nboot": settings.get("nboot"),
        "seed": settings.get("seed"),
        "prevalence": _ci(cons["pi"]),
        "likelihood_ratio_at_cuts": lr,
        "posterior_at_cuts": post,
        "estimated_cuts": estimated,
        "prevalence_by_split": by_split,
        "replicate_agreement_by_k": replicates,
        "lr_curve": curve,
    }


def _prevalence_by_split(R: dict) -> dict:
    """The framework's ``transport`` rows (``R``: its ``results.json``) of the
    release splits (:data:`TRANSPORT_SPLITS`, ``train_<tier>``): chains,
    residues, the prevalence pi and the posterior at each cut it states, each
    with its 95 % interval."""
    by_split = {}
    for row in R.get("transport", []):
        name = row.get("set")
        if name in TRANSPORT_SPLITS or str(name).startswith("train_"):
            by_split[name] = {
                "chains": row.get("chains"),
                "residues": row.get("residues"),
                "pi": {
                    "value": row["pi_em"],
                    "ci95": [row["pi_em_lo"], row["pi_em_hi"]],
                },
                "posterior_at_cuts": {
                    cut_label(c): {
                        "value": row[f"posterior_at_{c:.2f}"],
                        "ci95": [
                            row[f"posterior_at_{c:.2f}_lo"],
                            row[f"posterior_at_{c:.2f}_hi"],
                        ],
                    }
                    for c in CUTS
                    if f"posterior_at_{c:.2f}" in row
                },
            }
    return by_split


def _replicates_by_k(R: dict) -> dict:
    """Replicate agreement (binary kappa, disordered flips, residue pairs) of
    the framework's ``k_check`` below and from :data:`K_MIN_RELIABLE` on (its
    bins ``k1-9`` and ``k10-21``)."""
    replicates = {}
    for row in R.get("k_check", {}).get("replicates", []):
        if row.get("k") in ("k1-9", "k10-21"):
            key = f"k < {K_MIN_RELIABLE}" if row["k"] == "k1-9" else "k >= 10"
            replicates[key] = {
                "kappa_binary": _ci(row["kappa_binary"]),
                "disordered_flip": _ci(row["disordered_flip"]),
                "residue_pairs": row.get("n_residue_pairs"),
            }
    return replicates


def _data_roots() -> list[Path]:
    """Where a recorded input path may be made relative: the data root
    (``$TRIZOD_DATA_ROOT``) and this checkout."""
    return [paths.data_root(), paths.repo_root()]


def read_lr_curve(path, estimator: str = "interp") -> dict | None:
    """The consensus log-likelihood-ratio per 0.01 G bin (``logLR_<estimator>``
    of the framework's ``curves_bins.csv``), or None when the file is absent."""
    import csv

    path = Path(path)
    if not path.is_file():
        return None
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    column = f"logLR_{estimator}"
    if not rows or column not in rows[0]:
        return None
    rows.sort(key=lambda r: float(r["G_lo"]))
    return {
        "source": f"{CURVES_CSV}:{column}",
        "sha256": sha256_file(path),
        "bin_width": LR_BIN_WIDTH,
        "bin": "floor(G / bin_width), clipped to the last bin",
        "log_lr": [round(float(r[column]), 6) for r in rows],
    }


def posterior(pi: float, lr: float) -> float:
    """Posterior probability of disorder at prevalence ``pi`` and likelihood
    ratio ``lr`` (posterior odds = prior odds x LR)."""
    odds = pi / (1.0 - pi) * lr
    return odds / (1.0 + odds)
