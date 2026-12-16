#!/usr/bin/env python3
"""Build the final, de-duplicated TriZOD dataset for downstream clustering.

Inputs
------
* ``data/interim/scored/<tier>/scores.json`` — one JSON line per scored
  (entryID, stID, entity_assemID, entityID) tuple.
* ``tmp/bmrb_entries/<entryID>.pkl`` — pickled ``BmrbEntry`` objects from
  which we read assembly composition (used to flag bound complexes).

Steps
-----
1. Load the per-entry assembly composition from BMRB pkls and mark each
   entry as "single-entity protein" or "multi-molecule (bound)".  Bound
   means any of:
     * an assembly references more than one distinct non-water Entity
       (homo-oligomers reference ONE Entity repeatedly and count as one;
       a ``water`` Entity is not a binding partner), or
     * the entry contains a ``non-polymer`` entity (ligand, drug), or
     * the entry contains a nucleic-acid entity (DNA, RNA, or the
       DNA/RNA hybrid polymer type).
   Metal, ligand and oligomer metadata ride along as labels; see
   ``trizod.dataset.composition``. The reviewed override table
   (``trizod/dataset/data/bound_overrides.tsv``, see
   :mod:`trizod.dataset.bound_overrides`) then sets ``is_bound`` of entries
   that name their partner only outside their entity records. An overridden
   entry that holds a pinned TriZOD test chain (by ID, or by sequence at
   strict) or a CheZOD117 chain (by ID) stops the build.
2. Drop every row whose BMRB entry is on the committed withdrawn/unlisted
   list (``trizod/dataset/data/withdrawn_entries.tsv``, see
   :mod:`trizod.dataset.withdrawn`; audit I-06). This happens before
   deduplication, so a withdrawn chain lands in no tier pool, no training set
   and no test set, and a live entry with the identical sequence takes over
   as representative. The build reads the file only; it never calls BMRB.
3. For every row in the per-tier scores.json, attach the bound flag and
   compute a per-row quality score:
       quality = (bbshift_positions_post * bbshift_types_post)
                  − (max |POTENCI residual offset|, in sigma)
   Higher is better.  In ties, prefer the strictest tier.
   The offsets come out of ``off_<atom>_sigma`` (sigma) and
   ``total_off_<atom>_ppm`` (ppm) via :mod:`trizod.offsets`; the two are in
   different units and are never mixed.
4. Drop rows with no sequence / sequence < 20 residues, rows that are
   flagged "bound", placeholder sequences whose literal-"X" fraction
   exceeds ``MAX_UNKNOWN_FRACTION`` (audit I-08), and the chains of the
   hand-curated exclusion table (``trizod/dataset/data/excluded_chains.tsv``:
   deposited shifts known to be wrong). The drop counts are reported in that
   order and are mutually exclusive. A listed chain whose ID or sequence is in
   the pinned TriZOD test set stops the build: a test-set change is
   deliberate. So does a listed CheZOD117 chain (by ID, when the CheZOD117
   FASTA is present). Entries whose assemblies declare a partner outside
   their entity records while ``is_bound`` is false, after the override table,
   are written to ``declared_partners.tsv`` for review (known issue
   ``is_bound_partner_not_listed``).
5. Within each tier, group by exact ``seq`` and pick the highest-quality
   representative per sequence.  Carry the ranked list along so an
   external pipeline (mmseqs cluster representative override) can pick
   the best member of a similarity cluster too.
6. Write to ``<work-dir>/final_dataset/<tier>/``:
       <tier>.fasta            — deduplicated sequences, one per cluster
       <tier>_all_ranked.tsv   — every entry kept, with quality_score,
                                  cluster_repr flag, and metadata
       <tier>_summary.json     — counts (kept, dropped, dedup ratio)
   and to ``<work-dir>/final_dataset/``: ``_composition_cache.csv``,
   ``declared_partners.tsv`` and ``final_dataset_summary.json``.

Usage
-----
    uv run python -m trizod.dataset.build [--work-dir DIR] [--root DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from trizod.dataset.bound_overrides import (
    BOUND_OVERRIDES_TSV,
    apply_bound_overrides,
    load_bound_overrides,
)
from trizod.dataset.composition import declared_partners, detect_bound
from trizod.dataset.excluded import EXCLUDED_TSV, load_excluded
from trizod.dataset.paths import add_path_arguments, resolve_paths
from trizod.dataset.testset import RESOLVE_TIER
from trizod.dataset.tiers import TIER_ORDER
from trizod.dataset.withdrawn import WITHDRAWN_TSV, load_withdrawn
from trizod.io.fasta import read_fasta
from trizod.offsets import max_abs_offset, off_sigma_col, total_off_ppm_col
from trizod.pipeline import load_cached_entry
from trizod.provenance import file_sha256

TIER_RANK = {tier: rank for rank, tier in enumerate(TIER_ORDER, start=1)}
ATOMS = ["C", "CA", "CB", "H", "HA", "HB", "N"]

#: Offset columns read out of ``scores.json``, built from the shared helpers so
#: a rename cannot desynchronise this reader from the emitter (it did once: the
#: reader kept the pre-rename spelling, ``.get()`` returned None, ``or 0.0``
#: turned every offset into a perfect zero, and 58 of 12,745 exact-sequence
#: groups silently elected a different representative).
POTENCI_SIGMA_COLS = [off_sigma_col(a) for a in ATOMS]
TOTAL_PPM_COLS = [total_off_ppm_col(a) for a in ATOMS]

MIN_SEQ_LEN = 20

#: Placeholder gate (NMR-STAR audit I-08). Many 1990s depositions give the
#: polymer sequence as the literal unknown residue "X" everywhere except the
#: assigned residues (bmr1712: 250 X then SRDVHSKVISEE). ``MIN_SEQ_LEN`` counts
#: those X's, and MMseqs2 cannot align them, so a mostly-X chain both passes the
#: length screen and slips through leakage control (505_1_1_1, a Cu/Zn SOD that
#: is 111 of 118 X, hides a homolog of the CheZOD117 chain 15711_1_1_1). A row
#: whose X fraction EXCEEDS this value is dropped from every tier; exactly 0.2
#: is kept. 0.2 is the tolerant tier's ``max-x-fraction`` (``filter_defaults``
#: in ``trizod/trizod.py``), counted the same way (literal upper-case "X" over
#: the full sequence length), so the gate only changes the unfiltered tier.
#: Other non-amino-acid characters ("*", "Z", "'") are not counted and are
#: passed through unchanged.
MAX_UNKNOWN_FRACTION = 0.2
UNKNOWN_RESIDUE = "X"


def unknown_fraction(seq: str) -> float:
    """Fraction of ``seq`` that is the literal unknown residue "X" (0 if empty)."""
    return seq.count(UNKNOWN_RESIDUE) / len(seq) if seq else 0.0


def is_placeholder(seq: str, max_fraction: float = MAX_UNKNOWN_FRACTION) -> bool:
    """True when ``seq`` is a placeholder: X fraction strictly above the limit."""
    return unknown_fraction(seq) > max_fraction


def resolve_withdrawn_list(path: Path | str | None) -> Path:
    """The withdrawn/unlisted-entry list to apply (``None`` = the committed one)."""
    return WITHDRAWN_TSV if path is None else Path(path)


def drop_withdrawn(
    df: pd.DataFrame, withdrawn_ids
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into (kept, dropped) on BMRB entry ID membership."""
    hit = df["entryID"].astype(str).isin(set(withdrawn_ids))
    return df.loc[~hit].copy(), df.loc[hit].copy()


def resolve_excluded_list(path: Path | str | None) -> Path:
    """The exclusion table to apply (``None`` = the committed one)."""
    return EXCLUDED_TSV if path is None else Path(path)


def resolve_bound_overrides(path: Path | str | None) -> Path:
    """The ``is_bound`` override table to apply (``None`` = the committed one)."""
    return BOUND_OVERRIDES_TSV if path is None else Path(path)


def check_excluded_against_pin(
    excluded, seqs: dict[str, str], pinned, table: str = "exclusion table"
) -> None:
    """Stop when a chain to exclude (or one of another curated ``table``) is a
    pinned test chain, by ID or by sequence (``seqs``: chain ID -> scored
    sequence): the test set would change without a new pin."""
    pinned_seqs = set(pinned.values())
    hits = sorted(
        cid
        for cid in excluded
        if cid in pinned or (cid in seqs and seqs[cid] in pinned_seqs)
    )
    if hits:
        raise SystemExit(
            f"{hits} are on the {table} and in the pinned TriZOD test set (by ID "
            "or sequence): a test-set change is deliberate (a new pin, "
            f"trizod/dataset/testset.py), never a side effect of the {table}"
        )


def check_excluded_against_chezod117(
    excluded, chezod117, table: str = "exclusion table"
) -> None:
    """Stop when a chain to exclude (or one of another curated ``table``) is a
    CheZOD117 chain (by ID): the release labels those test_chezod117 whatever
    the table says."""
    hits = sorted(set(excluded) & set(chezod117))
    if hits:
        raise SystemExit(
            f"{hits} are on the {table} and in CheZOD117: CheZOD117 is the fixed "
            "external benchmark, which no curated table changes"
        )


#: Columns of ``<tier>_all_ranked.tsv``, in order.
ALL_RANKED_COLUMNS = (
    "ID", "entryID", "stID", "entity_assemID", "entityID",
    "tier", "tier_rank", "len", "n_bb_pos", "n_bb_types",
    "total_bbshifts", "shift_volume", "max_potenci_off",
    "max_total_off_ppm", "quality_score",
    "seq_rank_tier", "is_seq_repr_tier",
    "global_repr_ID", "global_repr_tier",
    "is_bound", "has_non_polymer", "has_nucleic",
    "has_metal", "has_metal_ion", "has_metal_cofactor",
    "has_water", "has_other_ligand",
    "metal_comp_ids", "ligand_comp_ids", "ligand_names",
    "multi_protein_assembly", "n_entities",
    "n_entity_assembly_rows", "n_copies", "has_conformational_isomer",
    "entity_name",
    "ionic_strength", "pH", "temperature", "seq",
)  # fmt: skip

#: Columns of ``declared_partners.tsv``.
DECLARED_PARTNER_COLUMNS = (
    "entryID",
    "declared_organic_ligands",
    "declared_metal_ions",
    "assembly_rows_without_entity",
)


def declared_partner_review(comp: dict, partners: dict) -> pd.DataFrame:
    """Unbound entries whose assemblies declare a partner outside their entity
    records (:func:`~trizod.dataset.composition.declared_partners`), sorted by
    entry ID: the review list of the known issue
    ``is_bound_partner_not_listed``. A declared count is no verdict: covalent
    tags, capping groups and free proteins are among them."""
    rows = [
        {"entryID": eid, **counts}
        for eid, counts in partners.items()
        if not comp.get(eid, {}).get("is_bound", True) and any(counts.values())
    ]
    df = pd.DataFrame(rows, columns=list(DECLARED_PARTNER_COLUMNS))
    return df.sort_values("entryID", key=lambda c: c.astype(int), ignore_index=True)


def build_composition_cache(pkl_dir: Path, partners: dict | None = None) -> dict:
    """Load every BMRB pkl once and return entryID -> composition dict.

    Failures -- a corrupt pickle or one of other parsing code, a classifier
    error -- are collected and raised at the end rather than swallowed: a stale
    ``tmp/bmrb_entries/`` cache must not reach ``_composition_cache.csv``.
    ``partners``, when given, is filled with entryID -> the partners the
    entry's assemblies declare outside its entity records
    (:func:`~trizod.dataset.composition.declared_partners`).
    """
    cache: dict[str, dict] = {}
    failures: list[tuple[str, str]] = []
    pkls = list(pkl_dir.glob("*.pkl"))
    print(f"Loading composition info from {len(pkls)} BMRB pkl files...")
    for i, pkl_path in enumerate(pkls):
        eid = pkl_path.stem
        entry = load_cached_entry(pkl_path)
        if entry is None:
            failures.append((eid, "corrupt, or written by other parsing code"))
        else:
            try:
                cache[eid] = detect_bound(entry)
                if partners is not None:
                    partners[eid] = declared_partners(entry)
            except Exception as exc:
                failures.append((eid, f"{type(exc).__name__}: {exc}"))
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1} / {len(pkls)} processed")
    if failures:
        shown = "\n".join(f"    {eid}: {msg}" for eid, msg in failures[:10])
        more = f"\n    ... and {len(failures) - 10} more" if len(failures) > 10 else ""
        raise RuntimeError(
            f"composition classifier failed on {len(failures)} of {len(pkls)} "
            f"BMRB pickles in {pkl_dir}:\n{shown}{more}\n"
            "A stale pickle cache is the usual cause — delete these pickles (or "
            "the directory) and let the pipeline re-parse the .str files."
        )
    return cache


def load_tier_scores(tier: str, release: Path) -> pd.DataFrame:
    """Read ``<release>/<tier>/scores.json`` (one JSON record per line) into
    one row per chain: its IDs, sequence and length, the backbone-shift counts
    the quality score uses, the largest POTENCI residual offset (sigma) and
    largest total offset (ppm) over all atoms, and the sample conditions; plus
    the columns ``tier`` and ``tier_rank``."""
    rows = []
    with (release / tier / "scores.json").open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            # Both raise if the column is absent -- a scores.json without it is
            # schema drift, and the only safe reaction is to stop. They return
            # None only when every atom's offset is null (nothing measurable),
            # which is a real "no penalty" and is spelled out below rather than
            # arrived at by coercing a missing key.
            max_potenci_off = max_abs_offset(r, POTENCI_SIGMA_COLS)
            max_total_off_ppm = max_abs_offset(r, TOTAL_PPM_COLS)
            rows.append(
                {
                    "ID": r["ID"],
                    "entryID": r["entryID"],
                    "stID": r["stID"],
                    "entity_assemID": r["entity_assemID"],
                    "entityID": r["entityID"],
                    "seq": r["seq"] or "",
                    "len": len(r["seq"] or ""),
                    "n_bb_pos": r["bbshift_positions_post"] or 0,
                    "n_bb_types": r["bbshift_types_post"] or 0,
                    "total_bbshifts": r["total_bbshifts"] or 0,
                    # sigma, and the tie-break term of quality_score below.
                    "max_potenci_off": (
                        0.0 if max_potenci_off is None else max_potenci_off
                    ),
                    # ppm, and the honest answer to "how badly was this chain
                    # re-referenced": the POTENCI residual is part of the
                    # correction too, so the LACS term alone understates it.
                    "max_total_off_ppm": (
                        0.0 if max_total_off_ppm is None else max_total_off_ppm
                    ),
                    "entity_name": r.get("entity_name") or "",
                    "ionic_strength": r.get("ionic_strength"),
                    "pH": r.get("pH"),
                    "temperature": r.get("temperature"),
                }
            )
    df = pd.DataFrame(rows)
    df["tier"] = tier
    df["tier_rank"] = TIER_RANK[tier]
    return df


def compute_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Lexicographic quality: higher tier_rank → more shifts → smaller residual.

    We expose all three components plus a flat composite score that is
    monotone in each (with sensible scaling) so it can be used downstream.
    """
    df = df.copy()
    df["shift_volume"] = df["n_bb_pos"] * df["n_bb_types"]
    df["quality_score"] = (
        df["tier_rank"] * 1_000_000.0
        + df["shift_volume"].astype(float)
        - df["max_potenci_off"].astype(float)
    )
    return df


def make_parser() -> argparse.ArgumentParser:
    """The option parser of ``trizod dataset build``."""
    ap = argparse.ArgumentParser(description=__doc__)
    add_path_arguments(ap)
    ap.add_argument(
        "--exclude-homo-oligomers",
        action="store_true",
        help=(
            "also drop rows whose entity appears on more than one _Entity_assembly "
            "record (n_copies >= 2). OFF by default: oligomeric state is annotated, "
            "not filtered, and n_copies is a conservative lower bound."
        ),
    )
    ap.add_argument(
        "--withdrawn-list",
        type=Path,
        default=None,
        help=(
            "TSV of withdrawn/unlisted BMRB entries to drop before dedup "
            f"(default: the committed {WITHDRAWN_TSV.name}; refresh it with "
            "`python -m trizod.dataset.withdrawn`)"
        ),
    )
    ap.add_argument(
        "--excluded-list",
        type=Path,
        default=None,
        help=(
            "TSV of chains kept out of training by hand (default: the committed "
            f"{EXCLUDED_TSV.name})"
        ),
    )
    ap.add_argument(
        "--bound-overrides",
        type=Path,
        default=None,
        help=(
            "TSV of reviewed entries whose is_bound the entity records get wrong "
            f"(default: the committed {BOUND_OVERRIDES_TSV.name})"
        ),
    )
    ap.add_argument(
        "--max-unknown-fraction",
        type=float,
        default=MAX_UNKNOWN_FRACTION,
        help=(
            "drop placeholder chains whose literal-'X' fraction exceeds this "
            f"(default: {MAX_UNKNOWN_FRACTION}; 1.0 disables the gate)"
        ),
    )
    return ap


def write_composition_tables(
    comp: dict, partners: dict, out: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write ``_composition_cache.csv`` (one row per entry: ``entryID`` and the
    fields of :func:`~trizod.dataset.composition.detect_bound`) and
    ``declared_partners.tsv`` (:func:`declared_partner_review`) into ``out``;
    return both tables."""
    comp_df = pd.DataFrame([{"entryID": eid, **c} for eid, c in comp.items()])
    comp_df.to_csv(out / "_composition_cache.csv", index=False)
    print(f"Wrote {out / '_composition_cache.csv'} (n={len(comp_df)})")
    review = declared_partner_review(comp, partners)
    review.to_csv(out / "declared_partners.tsv", sep="\t", index=False)
    print(
        f"  {len(review)} unbound entries declare a partner outside their entity "
        "records (declared_partners.tsv); review them for the known issue "
        "is_bound_partner_not_listed"
    )
    return comp_df, review


def override_composition(comp: dict, path: Path) -> tuple[dict, dict]:
    """Apply the ``is_bound`` override table at ``path``
    (:func:`~trizod.dataset.bound_overrides.apply_bound_overrides`) to ``comp``
    in place and report it. Returns the table and its summary block: file,
    SHA-256, number of entries and the entries changed, unchanged and not
    parsed."""
    overrides = load_bound_overrides(path)
    report = apply_bound_overrides(comp, overrides)
    print(
        f"  is_bound overrides ({path.name}): {len(overrides)} entries, changed "
        f"{len(report['changed'])}, already so {len(report['unchanged'])}"
        + (f", not parsed: {report['not_parsed']}" if report["not_parsed"] else "")
    )
    info = {
        "file": path.name,
        "sha256": file_sha256(path),
        "n_entries": len(overrides),
        **report,
    }
    return overrides, info


def check_override_chains(
    all_df: pd.DataFrame, overrides, pinned, chezod117=None
) -> None:
    """Stop when a chain of an overridden entry, whichever way it is set, is a
    pinned test chain (by ID) or shares a pinned sequence at strict, or is a
    CheZOD117 chain (``chezod117``, by ID). The pin is resolved by sequence
    against the strict pool, so only a chain scored at strict can move a test
    chain by sharing its sequence (51450_1_1_1, a tolerant copy of the test
    chain 51326_1_1_1, cannot)."""
    table = "is_bound override table"
    chains = sorted(all_df.loc[all_df["entryID"].isin(set(overrides)), "ID"].unique())
    at_strict = all_df["tier"] == RESOLVE_TIER
    strict_seqs = dict(zip(all_df.loc[at_strict, "ID"], all_df.loc[at_strict, "seq"]))
    check_excluded_against_pin(chains, strict_seqs, pinned, table)
    if chezod117 is not None:
        check_excluded_against_chezod117(chains, chezod117, table)


def load_all_tiers(scored: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    """Every tier's ``scores.json`` (:func:`load_tier_scores`) concatenated in
    ``TIER_ORDER``, each row marked with its tier, and the row count per tier.

    The tiers are nested (strict ⊂ moderate ⊂ tolerant ⊂ unfiltered), so a
    single (entryID, stID, entityAssemID, entityID) row appears in several
    per-tier scores.json files; that multiplicity is what lets the build pick
    the strictest tier each row belongs to."""
    all_rows = []
    raw_counts = {}
    for tier in TIER_ORDER:
        df_t = load_tier_scores(tier, scored)
        raw_counts[tier] = len(df_t)
        all_rows.append(df_t)
    return pd.concat(all_rows, ignore_index=True), raw_counts


def assign_global_representatives(kept_all: pd.DataFrame) -> pd.DataFrame:
    """Reduce the kept rows to one per chain, at its strictest tier, and name
    each sequence after its highest-quality chain across all tiers.

    Returns the rows with ``seq_rank_global``, ``is_global_seq_repr``,
    ``global_repr_ID`` and ``global_repr_tier`` added."""
    # Reduce each (ID) appearance to its strictest tier — quality_score
    # already has tier_rank * 1e6 baked in, so the highest-quality row
    # per ID is necessarily in the strictest tier where it was scored.
    kept_all = kept_all.sort_values("quality_score", ascending=False)
    kept_all = kept_all.drop_duplicates(subset=["ID"], keep="first")

    # Per-sequence representative: the highest-quality ID across all
    # tiers carries the canonical name used in every per-tier FASTA so
    # that mmseqs clusterupdate sees a consistent identifier set.
    # ID is a deterministic final tiebreak so ties on quality_score resolve
    # reproducibly (pandas' sort is not stable) rather than by chance.
    kept_all = kept_all.sort_values(
        ["seq", "quality_score", "ID"], ascending=[True, False, True]
    )
    kept_all["seq_rank_global"] = kept_all.groupby("seq").cumcount() + 1
    kept_all["is_global_seq_repr"] = kept_all["seq_rank_global"] == 1
    global_repr = kept_all.loc[
        kept_all["is_global_seq_repr"], ["seq", "ID", "tier"]
    ].rename(columns={"ID": "global_repr_ID", "tier": "global_repr_tier"})
    return kept_all.merge(global_repr, on="seq", how="left")


def write_tier(
    tier: str,
    kept_all: pd.DataFrame,
    out: Path,
    n_initial: int,
    drops: dict[str, int],
    max_unknown: float,
) -> dict:
    """Write the outputs of ``tier`` into ``<out>/<tier>/`` and print its report.

    The tier holds every chain of ``kept_all`` (one row per chain, at its
    strictest tier) that passes at least ``tier``. Its chains are ranked per
    sequence (``seq_rank_tier``: highest ``quality_score`` first, then by ID
    as a string) into ``<tier>_all_ranked.tsv``; ``<tier>.fasta`` holds one
    record per sequence; ``<tier>_summary.json`` gets the tier's scored rows
    (``n_initial``), the rows each screen dropped (``drops``, in screen order)
    and what was kept. Returns that summary."""
    # Tier is the cumulative (nested) set: every entry that passes
    # at least this tier.  We achieve that by selecting rows whose
    # strictest-tier rank is ≥ TIER_RANK[tier].
    tier_threshold = TIER_RANK[tier]
    df_t = kept_all[kept_all["tier_rank"] >= tier_threshold].copy()
    df_t = df_t.sort_values(
        ["seq", "quality_score", "ID"], ascending=[True, False, True]
    )
    df_t["seq_rank_tier"] = df_t.groupby("seq").cumcount() + 1
    df_t["is_seq_repr_tier"] = df_t["seq_rank_tier"] == 1

    tier_dir = out / tier
    tier_dir.mkdir(parents=True, exist_ok=True)
    df_t[list(ALL_RANKED_COLUMNS)].to_csv(
        tier_dir / f"{tier}_all_ranked.tsv", sep="\t", index=False
    )

    # FASTA: one record per sequence.  Header = global_repr_ID
    # (stable across tiers) but the row carrying it is the
    # highest-quality entry inside THIS tier.  Subsequent
    # clusterupdate steps therefore see the same identifier
    # for the same sequence in old (strict) and new (next-tier) DBs.
    repr_rows = df_t[df_t["is_seq_repr_tier"]].copy()
    repr_rows = repr_rows.drop_duplicates(subset=["seq"], keep="first")
    fasta_path = tier_dir / f"{tier}.fasta"
    with fasta_path.open("w") as fh:
        for _, row in repr_rows.iterrows():
            fh.write(
                f">{row['global_repr_ID']} "
                f"tier={row['tier']} "
                f"best_in_tier={row['ID']} "
                f"quality={row['quality_score']:.1f} "
                f"n_bb_pos={int(row['n_bb_pos'])} "
                f"n_bb_types={int(row['n_bb_types'])}\n{row['seq']}\n"
            )

    n_unique_seq = repr_rows["seq"].nunique()
    tier_summary = {
        "tier": tier,
        "initial_rows": int(n_initial),
        **drops,
        "kept_rows_after_filters": int(len(df_t)),
        "unique_sequences_kept": int(n_unique_seq),
        "fraction_dedup": (1 - n_unique_seq / len(df_t)) if len(df_t) else 0.0,
        "min_seq_len": MIN_SEQ_LEN,
        "max_unknown_fraction": max_unknown,
    }
    with (tier_dir / f"{tier}_summary.json").open("w") as fh:
        json.dump(tier_summary, fh, indent=2)
    print(
        f"  initial rows               : {n_initial}\n"
        f"  dropped (withdrawn entry)  : {drops['dropped_withdrawn']}\n"
        f"  dropped (seq < {MIN_SEQ_LEN} aa)      : {drops['dropped_short']}\n"
        f"  dropped (bound/multi-mol)  : {drops['dropped_bound']}\n"
        f"  dropped (X frac > {max_unknown})  : {drops['dropped_placeholder']}\n"
        f"  dropped (exclusion table)  : {drops['dropped_excluded']}\n"
        f"  kept rows                  : {len(df_t)}\n"
        f"  unique sequences (FASTA)   : {n_unique_seq} "
        f"({(n_unique_seq / len(df_t)) if len(df_t) else 0:.1%} of kept rows)\n"
        f"  wrote {fasta_path.name} and {tier}_all_ranked.tsv"
    )
    return tier_summary


def main(argv=None) -> None:
    args = make_parser().parse_args(argv)
    paths = resolve_paths(args.work_dir, args.root)
    out = paths.final_dataset

    out.mkdir(parents=True, exist_ok=True)

    partners: dict[str, dict] = {}
    comp = build_composition_cache(paths.pkl_dir, partners)
    print(f"Composition cache built: {len(comp)} entries")
    if not comp:
        raise SystemExit(f"no BMRB pkl files found in {paths.pkl_dir}")
    # Reviewed entries whose partner no entity record names: set before the
    # composition table (which the Parquet's is_bound reads) is written.
    overrides, bound_overrides_info = override_composition(
        comp, resolve_bound_overrides(args.bound_overrides)
    )
    comp_df, review = write_composition_tables(comp, partners, out)

    n_bound_global = int(comp_df["is_bound"].sum())
    n_total_global = len(comp_df)
    print(
        f"  global: {n_bound_global}/{n_total_global} "
        f"({n_bound_global / n_total_global:.1%}) flagged bound/multi-molecule"
    )

    all_df, raw_counts = load_all_tiers(paths.scored)

    # Withdrawn / unlisted BMRB entries (audit I-06) go before anything else,
    # in particular before dedup: a live entry with the identical sequence then
    # becomes the representative instead of the sequence vanishing with it.
    withdrawn_path = resolve_withdrawn_list(args.withdrawn_list)
    withdrawn = load_withdrawn(withdrawn_path)
    all_df, dropped_wd = drop_withdrawn(all_df, withdrawn)
    n_dropped_withdrawn_global = len(dropped_wd)
    withdrawn_dropped_ids = sorted(dropped_wd["ID"].unique())
    n_withdrawn_by_tier = dropped_wd.groupby("tier").size().to_dict()
    withdrawn_list_info = {
        "file": withdrawn_path.name,
        "sha256": file_sha256(withdrawn_path),
        "n_entries": len(withdrawn),
        "date_checked": max((e.date_checked for e in withdrawn.values()), default=None),
    }
    print(
        f"  withdrawn/unlisted BMRB entries: {len(withdrawn)} on "
        f"{withdrawn_path.name} (checked {withdrawn_list_info['date_checked']}); "
        f"dropped {n_dropped_withdrawn_global} rows "
        f"({len(withdrawn_dropped_ids)} chains) before dedup"
        + (f": {withdrawn_dropped_ids}" if withdrawn_dropped_ids else "")
    )

    # Chains kept out of training by hand. They are dropped with the row
    # screens below (before dedup), so an identical sequence of another entry
    # can still represent the sequence; none may be a pinned test chain or a
    # CheZOD117 chain.
    excluded_path = resolve_excluded_list(args.excluded_list)
    excluded = load_excluded(excluded_path)
    seqs = dict(zip(all_df["ID"], all_df["seq"]))
    pinned = read_fasta(paths.pinned_testset)
    chezod117 = read_fasta(paths.chezod117) if paths.chezod117.exists() else None
    check_excluded_against_pin(excluded, seqs, pinned)
    if chezod117 is not None:
        check_excluded_against_chezod117(excluded, chezod117)
    check_override_chains(all_df, overrides, pinned, chezod117)
    excluded_not_scored = sorted(set(excluded) - set(seqs))
    excluded_list_info = {
        "file": excluded_path.name,
        "sha256": file_sha256(excluded_path),
        "n_chains": len(excluded),
    }
    if excluded_not_scored:
        print(
            f"  exclusion table: {excluded_not_scored} are in no scored tier "
            "(nothing to exclude)"
        )

    all_df = all_df.merge(comp_df, on="entryID", how="left", suffixes=("", "_comp"))
    unclassified = sorted(all_df.loc[all_df["is_bound"].isna(), "entryID"].unique())
    if unclassified:
        raise SystemExit(
            f"{len(unclassified)} scored entries have no pickle in {paths.pkl_dir}, "
            f"so whether they are bound is unknown: {unclassified[:10]}"
        )
    # ``~`` on an object column is Python's bitwise invert (truthy for both
    # booleans), so the filter below needs a bool column
    all_df["is_bound"] = all_df["is_bound"].astype(bool)
    all_df = compute_quality(all_df)

    # Row screens, counted in order (short -> bound -> placeholder) so each
    # count is what that screen adds on top of the ones before it.
    is_short = all_df["len"] < MIN_SEQ_LEN
    universal_keep = ~is_short & ~all_df["is_bound"]
    n_dropped_short_global = int(is_short.sum())
    n_dropped_bound_global = int((~is_short & all_df["is_bound"]).sum())
    max_unknown = args.max_unknown_fraction
    is_placeholder_row = (
        all_df["seq"].map(lambda seq: is_placeholder(seq, max_unknown)).astype(bool)
    )
    dropped_placeholder = universal_keep & is_placeholder_row
    n_dropped_placeholder_global = int(dropped_placeholder.sum())
    placeholder_dropped_ids = sorted(all_df.loc[dropped_placeholder, "ID"].unique())
    universal_keep &= ~is_placeholder_row
    print(
        f"  placeholder sequences (X fraction > {max_unknown}): dropped "
        f"{n_dropped_placeholder_global} rows ({len(placeholder_dropped_ids)} chains)"
    )
    is_excluded_row = all_df["ID"].isin(set(excluded))
    dropped_excluded = universal_keep & is_excluded_row
    n_dropped_excluded_global = int(dropped_excluded.sum())
    excluded_dropped_ids = sorted(all_df.loc[dropped_excluded, "ID"].unique())
    universal_keep &= ~is_excluded_row
    print(
        f"  exclusion table ({excluded_path.name}): dropped "
        f"{n_dropped_excluded_global} rows ({len(excluded_dropped_ids)} chains)"
        + (f": {excluded_dropped_ids}" if excluded_dropped_ids else "")
    )
    n_dropped_oligomer_global = 0
    if args.exclude_homo_oligomers:
        is_oligomer = all_df["n_copies"].fillna(1).astype(float) >= 2
        n_dropped_oligomer_global = int((universal_keep & is_oligomer).sum())
        universal_keep &= ~is_oligomer
        print(
            f"  --exclude-homo-oligomers: dropping {n_dropped_oligomer_global} "
            "rows with n_copies >= 2"
        )
    kept_all = assign_global_representatives(all_df.loc[universal_keep].copy())

    overall_summary = {
        "composition_cache_size": int(len(comp_df)),
        "composition_flagged_bound": int(n_bound_global),
        "withdrawn_list": withdrawn_list_info,
        "global_dropped_withdrawn": n_dropped_withdrawn_global,
        "withdrawn_dropped_ids": withdrawn_dropped_ids,
        "global_dropped_short": n_dropped_short_global,
        "global_dropped_bound": n_dropped_bound_global,
        "max_unknown_fraction": max_unknown,
        "global_dropped_placeholder": n_dropped_placeholder_global,
        "placeholder_dropped_ids": placeholder_dropped_ids,
        "excluded_list": excluded_list_info,
        "global_dropped_excluded": n_dropped_excluded_global,
        "excluded_ids": excluded_dropped_ids,
        "excluded_not_scored": excluded_not_scored,
        "bound_overrides": bound_overrides_info,
        "declared_partner_review": {
            "file": "declared_partners.tsv",
            "entries": int(len(review)),
        },
        "global_dropped_homo_oligomer": n_dropped_oligomer_global,
        "global_unique_sequences": int(kept_all["seq"].nunique()),
        "tiers": {},
    }

    for tier in TIER_ORDER:
        print(f"\n=== Processing tier: {tier} ===")
        in_tier = all_df["tier"] == tier
        # the rows of this tier's scores.json each screen dropped, in order
        drops = {
            "dropped_withdrawn": int(n_withdrawn_by_tier.get(tier, 0)),
            "dropped_short": int((in_tier & is_short).sum()),
            "dropped_bound": int((in_tier & ~is_short & all_df["is_bound"]).sum()),
            "dropped_placeholder": int((in_tier & dropped_placeholder).sum()),
            "dropped_excluded": int((in_tier & dropped_excluded).sum()),
        }
        overall_summary["tiers"][tier] = write_tier(
            tier, kept_all, out, raw_counts[tier], drops, max_unknown
        )

    with (out / "final_dataset_summary.json").open("w") as fh:
        json.dump(overall_summary, fh, indent=2)
    print(f"\nWrote {out / 'final_dataset_summary.json'}")


if __name__ == "__main__":
    main()
