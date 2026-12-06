#!/usr/bin/env python3
"""Export the UdonPred v2 training view (JSONL) from the release Parquet.

The canonical release is ONE Parquet, one row per chain. This module writes the
view UdonPred v2 (github.com/DavidWagemann/UdonPred) trains on, generated from
that file and nothing else, so check F29 can prove the two agree::

    <out>/trizod_<tier>/{train,valid,test}.jsonl   one folder per training tier
    <out>/trizod_<tier>/{train,valid,test}.fasta   same records, for predict.py
    <out>/chezod117/test.{jsonl,fasta}
    <out>/README.md, <out>/export_summary.json

Record schema (UdonPred v2's, as in its figshare training data and read by its
code)::

    {"id": "<chain id>", "x_0": "<sequence>", "y": [g_1, ..., g_N]}

* ``x_0`` -- the loader treats every key starting with ``x_`` as a sequence
  input (``model/data.py`` ``extract_texts``: ``k.startswith("x_")``) and the
  evaluation notebook reads the sequence as ``x["x_0"]`` and the ID as
  ``x["id"]`` (``eval/eval.ipynb``).
* ``y`` -- the per-residue target, the continuous TriZOD G (``gscores``), with
  ``999.0`` wherever the Parquet ``mask`` is False or G is NaN. ``999`` is
  UdonPred's mask value (``model/losses.py`` ``flatten_and_mask(...,
  mask_value=999)``; ``DataCollator(padding=999)``). G values are written as
  scored, to 4 decimals: the Parquet's float64 value, so ``y == gscores``
  exactly (a float32 Parquet, up to v0.4.2, is rounded back to 4 decimals).
* No other keys. The loader would carry an extra string key through, but a
  per-residue list (``k``, say) would be padded with 999 and reach the model's
  ``forward(**kw)``; the trainer only reads the features named in
  ``config/data.yaml``. Matching the deposited schema exactly is the safe choice.

Membership (by the Parquet's ``split`` / ``train_tier`` / ``cluster_repr``):

* train + valid -- the tier's training representatives: ``split == "train"``
  with ``train_tier`` at or stricter than the tier (``TIER_ORDER``). Redundant
  cluster members are never exported.
* valid -- a seeded draw of whole HOMOLOGY COMPONENTS of those
  representatives (re-audit 2026-11-17b, item 3 / G37). An all-vs-all mmseqs
  search of the training representatives under the leakage rule
  (:func:`training_leakage_pairs`: >= 30 % identity over >= 80 % of either
  chain, >= 27 bits, every reported alignment, both directions -- the search
  of :func:`trizod.dataset.mmseqs.find_self_leaks`) links two
  representatives that meet it; a tier's components are the connected
  components of its representatives under those links (and under a shared
  ``cluster_repr``), each named after its naturally smallest member.
  Whole components are taken in a seeded random order
  (``random.Random(seed).shuffle`` of the naturally sorted component IDs) until
  valid holds ``round(fraction * n_chains)`` chains; a component larger than
  what is still missing stays in train (:func:`draw_valid_components`). No
  training chain meets the rule against a valid chain. UdonPred v2 ships
  pre-split files and states no fraction in code (v1 used 5-fold CV), so the
  default is 10 % of the chains. (Before, valid was drawn by whole
  50 %/80 % clusters; every representative heads its own, so that was a random
  10 % of representatives, 235 of 488 tolerant valid chains with a training
  homolog at the rule.)
* test -- ``split == "test_trizod"``, the TriZOD test set.
* chezod117 -- ``split == "test_chezod117"``; ``y`` is TriZOD G for those
  chains, not CheZOD Z.

Labels come from the Parquet row, i.e. from the ``label_tier_source`` tier's
record (``trizod.dataset.tiers.LABEL_SOURCE_RULE``), whichever tier is exported.

Usage
-----
    uv run --with pyarrow python -m trizod.dataset.export_jsonl \\
        --parquet <trizod_dataset.parquet> [--out DIR] \\
        [--tier tolerant --tier moderate --tier strict] \\
        [--valid-fraction 0.10] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from trizod.dataset import class_balance as cb
from trizod.dataset import mmseqs as mm
from trizod.dataset import release_info as ri
from trizod.dataset.ids import connected_components, natural_key
from trizod.dataset.tiers import (
    LABEL_SOURCE_RULE,
    TIER_ORDER,
    training_representatives,
)

#: UdonPred's per-residue mask value (``flatten_and_mask(..., mask_value=999)``).
MASK_VALUE = 999.0
#: Keys of every JSONL record, in order.
RECORD_FIELDS = ("id", "x_0", "y")
#: Training tiers exported by default; UdonPred v1 and v2 trained on tolerant.
DEFAULT_TIERS = ("tolerant", "moderate", "strict")
DEFAULT_VALID_FRACTION = 0.10
DEFAULT_SEED = 42
#: The leakage rule that keeps valid apart from train (the release's rule).
VALID_RULE = "either"

TEST_SPLIT = "test_trizod"
CHEZOD_SPLIT = "test_chezod117"
CHEZOD_FOLDER = "chezod117"

#: Parquet columns the view is built from (``label_tier_source`` is optional).
READ_COLUMNS = (
    "id",
    "sequence",
    "gscores",
    "mask",
    "split",
    "train_tier",
    "cluster_repr",
    "label_tier_source",
    "k",
)
#: ``label_tier_source`` and ``k`` are optional: without ``k`` the README
#: carries no class-balance table.
_REQUIRED = frozenset(READ_COLUMNS) - {"label_tier_source", "k"}

#: Parquet key-value metadata copied into ``export_summary.json``.
_META_KEYS = re.compile(
    r"version|commit|snapshot|split_values|cut|threshold|mask_semantics|"
    r"label_source|test_set|license|calibration|k_reliability"
)

#: The range a scored G must lie in, [0, 1] with a float tolerance of 1e-6;
#: :mod:`trizod.dataset.deploy_fasta` checks its labels against it too.
G_LO, G_HI = -1e-6, 1.0 + 1e-6


def tier_folder(tier: str) -> str:
    """The output folder of a training tier, e.g. ``trizod_tolerant``."""
    return f"trizod_{tier}"


# --------------------------------------------------------------------------- #
# labels and records
# --------------------------------------------------------------------------- #


def label_values(gscores, mask) -> list[float]:
    """Per-residue ``y``: G where labelled, :data:`MASK_VALUE` where not.

    A residue is masked where ``mask`` is False, or G is None/NaN. Labelled
    values are G as scored (:func:`~trizod.dataset.class_balance.scored_g`).
    """
    if len(gscores) != len(mask):
        raise ValueError(f"gscores ({len(gscores)}) and mask ({len(mask)}) differ")
    out: list[float] = []
    for g, m, s in zip(gscores, mask, cb.scored_g(gscores).tolist()):
        if not m or g is None or math.isnan(g):
            out.append(MASK_VALUE)
            continue
        if not G_LO <= g <= G_HI:
            raise ValueError(f"G = {g} outside [0, 1]")
        out.append(s)
    return out


def to_record(row: dict) -> dict:
    """One UdonPred JSONL record ``{"id", "x_0", "y"}`` from a Parquet row."""
    seq = row["sequence"]
    y = label_values(row["gscores"], row["mask"])
    if len(y) != len(seq):
        raise ValueError(f"{row['id']}: {len(y)} labels for {len(seq)} residues")
    return {"id": row["id"], "x_0": seq, "y": y}


# --------------------------------------------------------------------------- #
# membership
# --------------------------------------------------------------------------- #


def cluster_key(row: dict) -> str:
    """The 50 %/80 % cluster of a training representative (``cluster_repr``)."""
    return row.get("cluster_repr") or row["id"]


def training_leakage_pairs(reps) -> list[tuple[str, str]]:
    """``(a, b)`` ID pairs (``a < b``, sorted) of training representatives
    that meet the leakage rule (:data:`VALID_RULE`) against each other: one
    all-vs-all mmseqs search (:func:`trizod.dataset.mmseqs.find_self_leaks`,
    every reported alignment, both directions). mmseqs scratch lives in a
    temporary directory."""
    seqs = {r["id"]: r["sequence"] for r in reps}
    if len(seqs) < 2:
        return []
    if not shutil.which("mmseqs"):
        raise SystemExit(
            "mmseqs not found in PATH: the validation split is drawn over "
            "homology components of the training representatives"
        )
    mm.warn_mmseqs_version()
    return mm.self_leak_pairs(seqs, rule=VALID_RULE)


def _loosest_tier_pairs(ordered, tiers) -> list[tuple[str, str]]:
    """:func:`training_leakage_pairs` of the loosest of ``tiers``, whose
    training representatives hold every other tier's."""
    loosest = min(tiers, key=TIER_ORDER.index)
    return training_leakage_pairs(training_representatives(ordered, loosest))


def representative_components(reps, pairs) -> dict[str, str]:
    """:func:`connected_components` of the training representatives ``reps``,
    with representatives that share a ``cluster_repr`` joined as well."""
    by_cluster: dict[str, list[str]] = {}
    for r in reps:
        by_cluster.setdefault(cluster_key(r), []).append(r["id"])
    same_cluster = [(g[0], other) for g in by_cluster.values() for other in g[1:]]
    return connected_components([r["id"] for r in reps], [*pairs, *same_cluster])


def draw_valid_components(components: dict[str, str], fraction: float, seed: int):
    """The component IDs of the valid split: whole components of
    ``components`` (``{id: component ID}``), taken in a seeded random order of
    their naturally sorted IDs until they hold ``round(fraction * n_chains)``
    chains. A component larger than what is still missing is skipped, so it
    stays in train (a giant component must not turn a 10 % split into a third
    of the chains)."""
    sizes = Counter(components.values())
    order = sorted(sizes, key=natural_key)
    random.Random(seed).shuffle(order)
    left = round(fraction * len(components))
    valid = set()
    for cid in order:
        if left <= 0:
            break
        if sizes[cid] <= left:
            valid.add(cid)
            left -= sizes[cid]
    return valid


def crossing_pairs(train, valid, pairs) -> list[tuple[str, str]]:
    """The ``pairs`` with one end in ``train`` and the other in ``valid``
    (ID sets)."""
    return [
        (a, b)
        for a, b in pairs
        if (a in train and b in valid) or (a in valid and b in train)
    ]


def _exact_shared(a, b) -> int:
    """Number of distinct sequences that rows ``a`` and rows ``b`` share."""
    return len({r["sequence"] for r in a} & {r["sequence"] for r in b})


def build_views(
    rows,
    tiers=DEFAULT_TIERS,
    valid_fraction: float = DEFAULT_VALID_FRACTION,
    seed: int = DEFAULT_SEED,
    pairs=None,
    components: dict | None = None,
) -> dict[str, dict[str, list[dict]]]:
    """``{folder: {split: [rows]}}`` for every tier folder plus ``chezod117``.

    ``pairs`` are the leakage-rule pairs of training representatives
    (:func:`training_leakage_pairs`; computed with mmseqs over the loosest
    tier's representatives when None); ``valid`` is drawn over the components
    they form (:func:`representative_components`). ``components``, when
    given, is filled with ``{folder: {id: component ID}}``.

    Rows within a file are in natural ID order, so the output does not depend
    on the Parquet's row order. Raises ValueError on duplicate IDs, when a
    training sequence also occurs, exactly, in a test file, or when a pair
    crosses train and valid.
    """
    if not 0.0 <= valid_fraction < 1.0:
        raise ValueError(f"valid fraction must be in [0, 1): {valid_fraction}")
    ordered = sorted(rows, key=lambda r: natural_key(r["id"]))
    dup = [i for i, n in Counter(r["id"] for r in ordered).items() if n > 1]
    if dup:
        raise ValueError(f"{len(dup)} duplicate ids, e.g. {dup[:5]}")
    test = [r for r in ordered if r["split"] == TEST_SPLIT]
    chezod = [r for r in ordered if r["split"] == CHEZOD_SPLIT]
    if pairs is None and tiers:
        pairs = _loosest_tier_pairs(ordered, tiers)
    pairs = list(pairs or ())

    views: dict[str, dict[str, list[dict]]] = {}
    for tier in tiers:
        reps = training_representatives(ordered, tier)
        comp = representative_components(reps, pairs)
        valid = draw_valid_components(comp, valid_fraction, seed)
        folder = tier_folder(tier)
        views[folder] = {
            "train": [r for r in reps if comp[r["id"]] not in valid],
            "valid": [r for r in reps if comp[r["id"]] in valid],
            "test": test,
        }
        if components is not None:
            components[folder] = comp
        crossing = crossing_pairs(
            {r["id"] for r in views[folder]["train"]},
            {r["id"] for r in views[folder]["valid"]},
            pairs,
        )
        if crossing:  # cannot happen: valid holds whole components
            raise ValueError(f"{tier}: {len(crossing)} pairs cross train and valid")
        for name, held in (("test_trizod", test), ("test_chezod117", chezod)):
            n = _exact_shared(reps, held)
            if n:
                raise ValueError(
                    f"{tier}: {n} training sequence(s) also in {name} (exact "
                    "sequence match) -- the release leakage gate should prevent this"
                )
    views[CHEZOD_FOLDER] = {"test": chezod}
    return views


# --------------------------------------------------------------------------- #
# I/O
# --------------------------------------------------------------------------- #


def read_release(path, columns=READ_COLUMNS) -> tuple[list[dict], dict[str, str]]:
    """Rows (as dicts) and key-value metadata of a release Parquet."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment-dependent
        raise SystemExit(
            "pyarrow is required to read the release Parquet but is not a project "
            "dependency. Re-run with:  uv run --with pyarrow python -m "
            "trizod.dataset.export_jsonl ..."
        ) from exc
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    missing = sorted((set(columns) & _REQUIRED) - names)
    if missing:
        raise SystemExit(f"{path}: missing column(s) {missing}")
    cols = [c for c in columns if c in names]
    rows = pq.read_table(path, columns=cols).to_pylist()
    return rows, decoded_metadata(pf.schema_arrow)


def decoded_metadata(schema) -> dict[str, str]:
    """The key-value metadata of a pyarrow ``schema`` as text (empty if none)."""
    return {k.decode(): v.decode() for k, v in (schema.metadata or {}).items()}


def meta_json(meta: dict[str, str], key: str) -> dict | None:
    """The JSON object a metadata key holds, None when absent or not recorded."""
    try:
        value = json.loads(meta.get(key, ""))
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def write_views(views, out) -> dict[str, dict[str, dict]]:
    """Write every view file; returns ``{folder: {split: stats}}``."""
    out = Path(out)
    cache: dict[str, dict] = {}
    stats: dict[str, dict[str, dict]] = {}
    for folder, splits in views.items():
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        if (d / "hf").exists():
            print(
                f"  WARNING: {d / 'hf'} exists -- UdonPred loads that cached copy "
                "instead of the new JSONL; delete it before training"
            )
        stats[folder] = {}
        for split, rows in splits.items():
            jl, fa = d / f"{split}.jsonl", d / f"{split}.fasta"
            n_res = n_masked = 0
            with jl.open("w") as fj, fa.open("w") as ff:
                for r in rows:
                    rec = cache.get(r["id"])
                    if rec is None:
                        rec = cache[r["id"]] = to_record(r)
                    fj.write(json.dumps(rec, separators=(",", ":")) + "\n")
                    ff.write(f">{rec['id']}\n{rec['x_0']}\n")
                    n_res += len(rec["y"])
                    n_masked += sum(v == MASK_VALUE for v in rec["y"])
            st = {
                "n_records": len(rows),
                "n_residues": n_res,
                "n_masked": n_masked,
                "n_labelled": n_res - n_masked,
                "sha256": ri.sha256_file(jl),
                "bytes": jl.stat().st_size,
                "fasta_sha256": ri.sha256_file(fa),
            }
            if split in ("train", "valid"):
                st["n_clusters"] = len({cluster_key(r) for r in rows})
                st["train_tier_counts"] = dict(
                    sorted(Counter(r["train_tier"] for r in rows).items())
                )
            stats[folder][split] = st
    return stats


def _check_view_file(
    rel: str, path: Path, by_id: dict[str, dict]
) -> tuple[list[str], list[str]]:
    """The record IDs of one written JSONL file, in file order, and its
    problems against the Parquet rows ``by_id``: keys other than
    :data:`RECORD_FIELDS`, an ID the Parquet lacks, a differing sequence or
    length, and every residue whose ``y`` is not the Parquet's value
    (:func:`verify_views`)."""
    ids: list[str] = []
    problems: list[str] = []
    with path.open() as fh:
        for n, line in enumerate(fh, 1):
            rec = json.loads(line)
            if tuple(rec) != RECORD_FIELDS:
                problems.append(f"{rel}:{n}: keys {tuple(rec)}")
                continue
            rid = rec["id"]
            ids.append(rid)
            src = by_id.get(rid)
            if src is None:
                problems.append(f"{rel}: {rid} not in the Parquet")
                continue
            if rec["x_0"] != src["sequence"]:
                problems.append(f"{rel}: {rid}: sequence differs")
            y, g, m = rec["y"], src["gscores"], src["mask"]
            if not len(y) == len(g) == len(m) == len(src["sequence"]):
                problems.append(f"{rel}: {rid}: length mismatch")
                continue
            gs = cb.scored_g(g).tolist()
            for i, (yi, gi, mi, si) in enumerate(zip(y, g, m, gs)):
                masked = (not mi) or gi is None or math.isnan(gi)
                # exact on purpose: y is G as scored, so it equals si bit for bit
                if masked != (yi == MASK_VALUE) or (not masked and float(yi) != si):
                    problems.append(
                        f"{rel}: {rid}: residue {i}: y={yi} G={gi} mask={mi}"
                    )
    return ids, problems


def verify_views(out, rows, views, pairs=None) -> list[str]:
    """Check F29: the written files agree with the Parquet rows, by ``id``.

    Membership is re-derived from ``rows`` (not from ``views``) for every
    folder; every value is compared position by position: ``y == 999`` exactly
    where the Parquet masks the residue, ``y == gscores`` (as float64, G as
    scored: :func:`~trizod.dataset.class_balance.scored_g`) elsewhere.
    With ``pairs`` (the leakage-rule pairs of training representatives), a
    pair with one chain in a folder's train file and one in its valid file is
    a problem too (G37). Returns a list of problems (empty when the view is
    faithful).
    """
    out = Path(out)
    by_id = {r["id"]: r for r in rows}
    want_test = {r["id"] for r in rows if r["split"] == TEST_SPLIT}
    problems: list[str] = []
    for folder, splits in views.items():
        seen: dict[str, set[str]] = {}
        for split in splits:
            rel = f"{folder}/{split}.jsonl"
            path = out / rel
            if not path.is_file():
                problems.append(f"{rel}: missing")
                continue
            ids, file_problems = _check_view_file(rel, path, by_id)
            problems += file_problems
            if len(ids) != len(set(ids)):
                problems.append(f"{rel}: duplicate ids")
            seen[split] = set(ids)
        # membership re-derived from the Parquet columns
        if folder == CHEZOD_FOLDER:
            want = {"test": {r["id"] for r in rows if r["split"] == CHEZOD_SPLIT}}
        else:
            tier = folder.removeprefix("trizod_")
            reps = {r["id"] for r in training_representatives(rows, tier)}
            got = seen.get("train", set()) | seen.get("valid", set())
            if got != reps or seen.get("train", set()) & seen.get("valid", set()):
                problems.append(f"{folder}: train+valid != {tier} representatives")
            crossing = crossing_pairs(
                seen.get("train", set()), seen.get("valid", set()), pairs or ()
            )
            if crossing:
                problems.append(
                    f"{folder}: {len(crossing)} train/valid pairs meet the leakage "
                    f"rule, e.g. {crossing[:3]}"
                )
            want = {"test": want_test}
        if seen.get("test") != want["test"]:
            problems.append(f"{folder}: test membership differs from the Parquet")
    return problems


# --------------------------------------------------------------------------- #
# summary + README
# --------------------------------------------------------------------------- #

UDONPRED_SCHEMA_SOURCES = {
    "repository": "https://github.com/DavidWagemann/UdonPred (commit 80c5f0a)",
    "layout": "model/data.py:292-296 (train.jsonl, test.jsonl, valid.jsonl per dataset path)",
    "x_": "model/data.py:159 (x_columns = keys starting with 'x_')",
    "id_x_0_y": "eval/eval.ipynb:98 (x['id'], x['y']) and :507-513 (x['id'], x['x_0'], x['y'])",
    "mask_value": "model/losses.py:16-34 (flatten_and_mask(..., mask_value=999)); "
    "model/data.py:523 (DataCollator padding=999)",
    "dataset_name": "model/data.py:301-302 (dataset name = basename of the path; "
    "must equal its key in config/data.yaml)",
    "training_data": "figshare 10.6084/m9.figshare.31444642 ({train,valid,test}.{jsonl,fasta})",
}


def _source_metadata(meta: dict[str, str]) -> dict[str, str]:
    """The Parquet metadata keys :data:`_META_KEYS` selects."""
    return {k: v for k, v in meta.items() if _META_KEYS.search(k)}


def class_balance(rows, meta) -> list[dict] | None:
    """The F33 class-balance table of the release (None without ``k``)."""
    if not rows or any("k" not in r for r in rows):
        return None
    rows = [{**r, "length": len(r["sequence"])} for r in rows]
    return cb.compute(rows, meta_json(meta, "calibration"))


def component_summary(views, components, pairs) -> tuple[dict, dict]:
    """``({folder: counts}, {folder: {component ID: [members]}})`` of the
    valid draw: per tier folder the number of components, of singletons, the
    largest component, the number of rule pairs inside the tier, of valid
    components and chains, and of rule pairs across train and valid (0); and
    the components drawn into valid with their members."""
    stats, drawn = {}, {}
    for folder, comp in components.items():
        members: dict[str, list[str]] = {}
        for rid, cid in comp.items():
            members.setdefault(cid, []).append(rid)
        valid_ids = {r["id"] for r in views[folder]["valid"]}
        train_ids = {r["id"] for r in views[folder]["train"]}
        valid_comps = sorted({comp[i] for i in valid_ids}, key=natural_key)
        sizes = [len(m) for m in members.values()]
        stats[folder] = {
            "n_components": len(members),
            "n_singletons": sum(s == 1 for s in sizes),
            "largest": max(sizes, default=0),
            "n_pairs": sum(a in comp and b in comp for a, b in pairs),
            "n_valid_components": len(valid_comps),
            "n_valid_chains": len(valid_ids),
            "n_train_valid_pairs": len(crossing_pairs(train_ids, valid_ids, pairs)),
        }
        drawn[folder] = {
            cid: sorted(members[cid], key=natural_key) for cid in valid_comps
        }
    return stats, drawn


def build_summary(
    parquet,
    rows,
    meta,
    views,
    stats,
    tiers,
    fraction,
    seed,
    problems,
    components=None,
    pairs=(),
):
    """``export_summary.json``: the record schema and its UdonPred sources,
    the release the view was made from, the valid draw (seed, fraction,
    components), every written file with its counts and checksums, the valid
    IDs and the F29 problems (the first 50, and their number)."""
    files = {}
    for folder, splits in stats.items():
        for split, st in splits.items():
            fasta = {"n_records": st["n_records"], "sha256": st["fasta_sha256"]}
            files[f"{folder}/{split}.jsonl"] = {
                k: v for k, v in st.items() if k != "fasta_sha256"
            }
            files[f"{folder}/{split}.fasta"] = fasta
    split_counts = dict(sorted(Counter(r["split"] for r in rows).items()))
    comp_stats, comp_drawn = component_summary(views, components or {}, pairs)
    return {
        "view": "UdonPred v2 JSONL",
        "schema": {
            "fields": list(RECORD_FIELDS),
            "id": "Parquet id (BMRB entry_entity_assembly_shift-table)",
            "x_0": "Parquet sequence (one-letter, as scored)",
            "y": "Parquet gscores (TriZOD G, continuous, 0-1) per residue; "
            f"{MASK_VALUE} where mask is False or G is NaN",
            "mask_value": MASK_VALUE,
            "udonpred_sources": UDONPRED_SCHEMA_SOURCES,
        },
        "label_source": LABEL_SOURCE_RULE,
        "dataset_version": meta.get("dataset_version"),
        "test_set": meta_json(meta, "test_set"),
        "cuts": meta_json(meta, "cuts") or ri.cut_block(),
        "class_balance": class_balance(rows, meta),
        "source": {
            "path": str(Path(parquet).resolve()),
            "sha256": ri.sha256_file(parquet),
            "num_rows": len(rows),
            "metadata": _source_metadata(meta),
        },
        "code_commit": ri.code_commit(),
        "tiers": list(tiers),
        "seed": seed,
        "valid_fraction": fraction,
        "valid_unit": "homology component: the connected components of the "
        "tier's training representatives, two representatives joined when any "
        "alignment between them meets the leakage rule (valid_rule) in one "
        "all-vs-all mmseqs search, or when they share a cluster_repr; "
        "whole components in random.Random(seed).shuffle order of the naturally "
        "sorted component IDs (a component's ID is its naturally smallest "
        "member) until valid holds round(fraction * n_chains) chains per tier; "
        "a component larger than what is still missing stays in train",
        "valid_rule": mm.describe_rule(VALID_RULE),
        "mmseqs_version": mm.mmseqs_version(),
        "components": comp_stats,
        "valid_components": comp_drawn,
        "test_definition": f"split == {TEST_SPLIT}",
        "split_counts": split_counts,
        "not_exported": {s: split_counts.get(s, 0) for s in ("redundant", "excluded")},
        "files": files,
        "valid_ids": {
            f: [r["id"] for r in s["valid"]] for f, s in views.items() if "valid" in s
        },
        "f29_problems": problems[:50],
        "f29_n_problems": len(problems),
    }


def render_readme(summary: dict) -> str:
    """The view's ``README.md``, from its :func:`build_summary`."""
    n = {rel: st["n_records"] for rel, st in summary["files"].items()}
    n_test = n[f"{tier_folder(summary['tiers'][0])}/test.jsonl"]
    n_chezod = n[f"{CHEZOD_FOLDER}/test.jsonl"]
    pct = round(summary["valid_fraction"] * 100)
    comps = summary.get("components") or {}
    comp_counts = "; ".join(
        f"`{folder}/`: {st['n_valid_components']} of {st['n_components']} "
        f"components, {st['n_valid_chains']} chains"
        for folder, st in comps.items()
    )

    def scope(tier):
        if tier == TIER_ORDER[-1]:
            return f"{tier} training representatives"
        return f"training representatives at {tier} or stricter"

    rows = []
    for tier in summary["tiers"]:
        d = tier_folder(tier)
        rows.append(
            f"| `{d}/` | {n[d + '/train.jsonl']} | {n[d + '/valid.jsonl']} "
            f"| {n[d + '/test.jsonl']} "
            f"| {scope(tier)}; TriZOD test set |"
        )
    test_set = summary.get("test_set") or {}
    test_name = test_set.get("label") or f"{ri.TEST_SET_NAME} (n = {n_test})"
    cuts = summary.get("cuts") or ri.cut_block()
    version = summary.get("dataset_version")
    lines = [
        "# TriZOD: UdonPred v2 training view",
        "",
        (f"TriZOD dataset v{version}. " if version else "")
        + "Generated by `trizod dataset export-jsonl` from the release Parquet "
        f"`{Path(summary['source']['path']).name}` "
        f"(SHA-256 `{summary['source']['sha256']}`). Every file here is derived "
        "from that one file; `export_summary.json` records counts, checksums, "
        "the seed and the validation IDs.",
        "",
        "## Layout",
        "",
        "| Folder | train | valid | test | Content |",
        "|---|---:|---:|---:|---|",
        *rows,
        f"| `{CHEZOD_FOLDER}/` | | | {n_chezod} "
        "| CheZOD117 chains, labelled with TriZOD G (not CheZOD Z) |",
        "",
        "Each folder also holds `{split}.fasta` with the same records "
        "(`>id`, sequence) for `predict.py`.",
        "",
        "## Record schema",
        "",
        "One JSON object per line, exactly the keys of UdonPred v2's own data:",
        "",
        "```json",
        '{"id": "10028_1_1_1", "x_0": "GSSGSSG...", "y": [999.0, 0.8123, 0.7, ...]}',
        "```",
        "",
        "- `id`: the Parquet `id` (BMRB entry, entity, assembly, shift table).",
        "- `x_0`: the sequence. UdonPred embeds every key starting with `x_`.",
        "- `y`: per-residue continuous G (Parquet `gscores`), `999.0` wherever "
        "the Parquet `mask` is false (NaN in the Parquet). UdonPred drops 999 "
        "from the loss (`flatten_and_mask`). Values are G as scored, to 4 "
        "decimals: the Parquet's float64 value, so `y == gscores`.",
        "",
        "## Splits",
        "",
        "- **train/valid**: the tier's training representatives (`split == "
        '"train"` and `train_tier` at or stricter than the tier). Redundant '
        "cluster members are not exported. Tolerant is the default UdonPred "
        "trained on; moderate and strict are stricter, smaller subsets.",
        f"- **valid**: {pct} % of the tier's training chains, as whole "
        f"homology components drawn with seed {summary['seed']}; a component "
        "larger than what is still missing stays in train. An all-vs-all "
        "search of the tier's training representatives joins two of them into "
        "one component when any alignment between them meets the leakage rule "
        f"({summary['valid_rule']}), and whole components go to valid, so no "
        "training chain meets the leakage rule against a valid chain"
        + (f" ({comp_counts})" if comp_counts else "")
        + ". Homologues below the rule (under 30 % identity, under 80 % "
        "coverage of both chains, or under 27 bits) can still fall on both "
        "sides; `export_summary.json` lists the valid components and their "
        "members.",
        f"- **test**: the final TriZOD test set, {test_name}, "
        '`split == "test_trizod"`, identical in every tier folder.',
        "",
        "## Labels and cuts",
        "",
        "`y` is the continuous G-score, the training target. The cuts below are "
        "for evaluation and are metadata, never part of `y`: "
        f"{cuts['rule']}. Zones: ordered {cuts['ordered']}; disordered "
        f"{cuts['disordered']}; confidently disordered "
        f"{cuts['confidently_disordered']}.",
        "",
        f"- {cuts['k_note']}.",
        "",
        *_class_balance_lines(summary.get("class_balance")),
        "## Using it with UdonPred v2",
        "",
        "Copy a tier folder to `data/<name>/` and give `config/data.yaml` a block "
        "whose key equals `<name>`: UdonPred names a dataset after the basename of "
        "its path and looks its losses up under that key. For example, copy "
        "`trizod_tolerant/` to `data/trizod/` and keep the shipped `trizod:` block. "
        "Delete `data/<name>/hf/` before retraining on a new export: UdonPred "
        "caches the embedded dataset there and reuses it.",
        "",
        "## Caveats",
        "",
        "- Labels are read from the Parquet row, i.e. from the record of the tier "
        "named in `label_tier_source`, whichever tier folder they appear in.",
        "- The per-residue shift count `k` is not exported. The release recommends "
        "k >= 10 for reproducible labels; read `k` from the Parquet by `id` to "
        "weight or filter.",
        "- Test sets have changed between releases; see the test-set crosswalk "
        "before comparing a model trained here with one trained on an earlier "
        "release.",
        "",
    ]
    return "\n".join(lines)


def _class_balance_lines(table) -> list[str]:
    """The README's class-balance section; none without a table."""
    if not table:
        return []
    return [
        "## Class balance",
        "",
        cb.markdown(table),
        "",
        cb.notes(),
        "",
    ]


def export(
    parquet,
    out,
    tiers=DEFAULT_TIERS,
    valid_fraction: float = DEFAULT_VALID_FRACTION,
    seed: int = DEFAULT_SEED,
) -> dict:
    """Read the Parquet, write every view, verify it (F29, and that no
    leakage-rule pair crosses train and valid) and summarise."""
    out = Path(out)
    rows, meta = read_release(parquet)
    ordered = sorted(rows, key=lambda r: natural_key(r["id"]))
    pairs = _loosest_tier_pairs(ordered, tiers) if tiers else []
    components: dict[str, dict[str, str]] = {}
    views = build_views(
        rows,
        tiers=tiers,
        valid_fraction=valid_fraction,
        seed=seed,
        pairs=pairs,
        components=components,
    )
    stats = write_views(views, out)
    problems = verify_views(out, rows, views, pairs=pairs)
    summary = build_summary(
        parquet,
        rows,
        meta,
        views,
        stats,
        tiers,
        valid_fraction,
        seed,
        problems,
        components=components,
        pairs=pairs,
    )
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "README.md").write_text(render_readme(summary))
    if problems:
        raise RuntimeError(
            f"F29 failed: {len(problems)} disagreement(s) between the view and "
            f"the Parquet, e.g. {problems[:3]} (see {out / 'export_summary.json'})"
        )
    return summary


def main(argv=None) -> None:
    """``trizod dataset export-jsonl``: write and verify the view, then print
    its counts."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parquet", type=Path, required=True, help="release Parquet")
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output directory (default: <parquet dir>/udonpred)",
    )
    ap.add_argument(
        "--tier",
        action="append",
        choices=TIER_ORDER,
        help=f"training tier to export, repeatable (default: {', '.join(DEFAULT_TIERS)})",
    )
    ap.add_argument(
        "--valid-fraction",
        type=float,
        default=DEFAULT_VALID_FRACTION,
        help="share of each tier's training chains drawn into valid, as whole "
        "homology components (default: %(default)s)",
    )
    ap.add_argument(
        "--seed", type=int, default=DEFAULT_SEED, help="(default: %(default)s)"
    )
    args = ap.parse_args(argv)

    tiers = tuple(dict.fromkeys(args.tier)) if args.tier else DEFAULT_TIERS
    out = args.out or args.parquet.parent / "udonpred"
    summary = export(args.parquet, out, tiers, args.valid_fraction, args.seed)

    print(f"Wrote UdonPred v2 view -> {out}")
    for rel, st in summary["files"].items():
        if rel.endswith(".jsonl"):
            print(
                f"  {rel:32s} {st['n_records']:6d} records "
                f"{st['n_residues']:8d} residues {st['n_masked']:7d} masked"
            )
    print(f"  not exported: {summary['not_exported']}")
    print(f"  seed {summary['seed']}, valid fraction {summary['valid_fraction']}")
    print("  F29: view == Parquet (every value, by id)")


if __name__ == "__main__":
    main()
