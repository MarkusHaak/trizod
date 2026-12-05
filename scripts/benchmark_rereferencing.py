#!/usr/bin/env python3
"""Benchmark re-referencing methods using synthetic data with known offsets.

Following Reid Alderson's proposed approach (2026-04-01):
1. Generate ground-truth random-coil shifts with POTENCI
2. Corrupt with known per-atom offsets
3. Run each method → compare recovered vs known offsets
4. Add noise for realism

Scoring. An offset counts as recovered when the error is at most the POTENCI
weight of its atom (REFINED_WEIGHTS: about 0.2 ppm for 13C, 0.47 for N, 0.07 for
H, 0.03 for HA). Offsets no larger than that weight are not scored, since an
answer of zero would pass them; the "zero" row (no correction) shows what doing
nothing gets. MAE and recovery rate are taken over the cases every method
determined; coverage gives the share each method determined.

Usage:
    uv run python scripts/benchmark_rereferencing.py
    uv run python scripts/benchmark_rereferencing.py --output benchmark-rereferencing.md
"""

import argparse
import logging
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trizod.constants import BACKBONE_ATOMS, REFINED_WEIGHTS
from trizod.lacs import compute_lacs_offsets
from trizod.potenci import potenci
from trizod.scoring.scoring import (
    compare_to_predicted,
    compute_offsets,
    compute_running_offsets,
    compute_weighted_diffs,
    compute_zscores,
    convert_to_triplet_data,
    get_outlier_mask,
)

logger = logging.getLogger(__name__)

# --- Test sequences (diverse length and composition) ---
SEQUENCES = {
    "ubiquitin_76": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
    "alpha_synuclein_140": "MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVTGVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA",
    "gb1_56": "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",
    "short_idp_30": "GGGSASGGGSGSAGSGGSGSAGGSGGSAGS",
    "lysozyme_129": "KVFGRCELAAALKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDGRTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL",
    "collagen_like_50": "GPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGPPGP",
    "charged_50": "EEEEKKKKDDDDRRRRHHHHEEEEKKKKDDDDRRRRHHHHEEEEKKKKDDDD"[:50],
    "aromatic_rich_60": "MFYWFYWFYWFYWFYWGGGGGFYWFYWFYWFYWFYWGGGGGFYWFYWFYWFYWFYWGGGGG",
    "proline_rich_45": "PPPPAGPPPPAGPPPPAGPPPPAGPPPPAGPPPPAGPPPPAGPPPPA",
    "mixed_100": "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWY",
}

# --- Offset scenarios ---
OFFSET_SCENARIOS = {
    "small": {
        "CA": 0.5,
        "CB": 0.5,
        "C": 0.3,
        "N": 0.5,
        "H": 0.05,
        "HA": 0.02,
        "HB": 0.02,
    },
    "medium": {
        "CA": 1.5,
        "CB": 1.5,
        "C": 0.8,
        "N": 1.2,
        "H": 0.10,
        "HA": 0.05,
        "HB": 0.05,
    },
    "large": {
        "CA": 3.0,
        "CB": 3.0,
        "C": 1.5,
        "N": 2.0,
        "H": 0.20,
        "HA": 0.10,
        "HB": 0.10,
    },
    "negative_medium": {
        "CA": -1.5,
        "CB": -1.5,
        "C": -0.8,
        "N": -1.2,
        "H": -0.10,
        "HA": -0.05,
        "HB": -0.05,
    },
    "mixed_sign": {
        "CA": 1.5,
        "CB": 1.5,
        "C": -0.8,
        "N": 1.2,
        "H": -0.10,
        "HA": 0.05,
        "HB": 0.05,
    },
}

# --- Benchmark tiers (Reid Alderson's proposal) ---
# (tier_name, noise_frac, ss_fraction): noise_frac scales the Gaussian noise
# (standard deviation noise_frac x REFINED_WEIGHTS of the atom), ss_fraction
# the secondary-structure perturbations of the first and last 30 % of residues.
TIERS = [
    ("T1_clean", 0.0, 0.0),
    ("T2_low_noise", 0.05, 0.0),
    ("T2_high_noise", 0.15, 0.0),
    ("T3_ss_clean", 0.0, 1.0),
    ("T3_ss_noisy", 0.10, 1.0),
]

# --- Secondary structure perturbations (Tier 3) ---
# Typical secondary chemical shifts from Wishart & Sykes 1994
# These are added ON TOP of random-coil + offset + noise
SS_PERTURBATIONS = {
    "helix": {
        "CA": 3.1,
        "CB": -0.4,
        "C": 2.1,
        "HA": -0.4,
        "H": -0.1,
        "N": 1.6,
        "HB": 0.0,
    },
    "sheet": {
        "CA": -1.5,
        "CB": 2.2,
        "C": -1.3,
        "HA": 0.5,
        "H": 0.3,
        "N": -1.3,
        "HB": 0.0,
    },
}


def generate_potenci_shifts(seq, temperature=298.0, pH=7.0, ion=0.1):
    """Generate POTENCI random-coil predictions and convert to arrays, with the
    pipeline's pH-correction rule."""
    predshiftdct = potenci.get_pred_shifts(
        seq, temperature, pH, ion, use_ph_corr=potenci.uses_ph_corr(pH)
    )

    n = len(seq)
    shifts_arr = np.full((n, 7), np.nan)
    mask = np.full((n, 7), False)

    for (res, _aa), atom_shifts in predshiftdct.items():
        i = res - 1
        for j, at in enumerate(BACKBONE_ATOMS):
            if at in atom_shifts and atom_shifts[at] is not None:
                shifts_arr[i, j] = atom_shifts[at]
                mask[i, j] = True

    return shifts_arr, mask, predshiftdct


def corrupt_shifts(
    shifts_arr, mask, offsets, noise_frac=0.0, ss_fraction=0.0, rng=None
):
    """Add known offsets, optional noise, and optional secondary structure perturbations.

    ss_fraction: fraction of residues to perturb with helix/sheet shifts.
    First 30% of sequence gets helix perturbations, last 30% gets sheet,
    middle 40% stays random coil. ``rng`` draws the noise (one per case).
    """
    corrupted = shifts_arr.copy()
    n = corrupted.shape[0]

    # Apply systematic offset (the referencing error we want methods to detect)
    for j, at in enumerate(BACKBONE_ATOMS):
        if at in offsets:
            corrupted[mask[:, j], j] += offsets[at]

    # Apply Gaussian noise
    if noise_frac > 0:
        rng = rng if rng is not None else np.random.default_rng(42)
        for j, at in enumerate(BACKBONE_ATOMS):
            noise_std = REFINED_WEIGHTS[at] * noise_frac
            noise = rng.normal(0, noise_std, size=n)
            corrupted[mask[:, j], j] += noise[mask[:, j]]

    # Apply secondary structure perturbations
    if ss_fraction > 0:
        helix_end = int(n * 0.3)
        sheet_start = int(n * 0.7)
        for j, at in enumerate(BACKBONE_ATOMS):
            # Helix region: first 30%
            for i in range(helix_end):
                if mask[i, j]:
                    corrupted[i, j] += SS_PERTURBATIONS["helix"][at] * ss_fraction
            # Sheet region: last 30%
            for i in range(sheet_start, n):
                if mask[i, j]:
                    corrupted[i, j] += SS_PERTURBATIONS["sheet"][at] * ss_fraction

    return corrupted


def run_lacs(seq, corrupted_arr, mask):
    """Run LACS on corrupted shifts. HB gets no LACS offset (None)."""
    seq_nums = np.arange(1, len(seq) + 1)
    obs_shifts = {}
    for j, at in enumerate(BACKBONE_ATOMS):
        if at == "HB":
            continue  # no LACS relation covers HB
        arr = np.full(len(seq), np.nan)
        arr[mask[:, j]] = corrupted_arr[mask[:, j], j]
        obs_shifts[at] = arr

    result = compute_lacs_offsets(seq, seq_nums, obs_shifts)
    return {at: result.get(at) for at in BACKBONE_ATOMS}


def run_trizod_global(corrupted_arr, mask, predshiftdct):
    """Run TriZOD's global offset correction."""
    # compare_to_predicted writes into its input
    diff_arr, _, cmp_mask = compare_to_predicted(
        predshiftdct, corrupted_arr.copy(), mask
    )

    # Initial Z-scores for outlier detection
    weighted_diffs, abs_wd = compute_weighted_diffs(diff_arr, cmp_mask)
    zscores = compute_zscores(abs_wd, cmp_mask.sum(axis=1), cmp_mask)
    zt, kt = convert_to_triplet_data(abs_wd, cmp_mask)
    zscores_t = compute_zscores(zt, kt, cmp_mask)
    outlier_mask = get_outlier_mask(
        zscores_t, zscores, abs_wd, cmp_mask, cdf_threshold=6.0
    )

    offsets = compute_offsets(weighted_diffs, cmp_mask & ~outlier_mask, min_AIC=6.0)
    # Convert back from weighted to ppm
    return {at: offsets[at] * REFINED_WEIGHTS[at] for at in BACKBONE_ATOMS}


def run_trizod_rolling(corrupted_arr, mask, predshiftdct):
    """Run TriZOD's rolling window offset correction."""
    diff_arr, _, cmp_mask = compare_to_predicted(
        predshiftdct, corrupted_arr.copy(), mask
    )

    result = compute_running_offsets(diff_arr, cmp_mask, min_AIC=6.0)
    if result is None:
        return dict.fromkeys(BACKBONE_ATOMS, None)
    # Running offsets are already in weighted space, convert to ppm
    return {at: result.get(at, 0.0) * REFINED_WEIGHTS[at] for at in BACKBONE_ATOMS}


def evaluate_recovery(true_offsets, recovered_offsets):
    """Compare recovered offsets against true offsets.

    ``scored``: the true offset exceeds the atom's tolerance (its POTENCI
    weight), so an answer of zero would miss it. ``detected``: scored, and the
    recovered offset lies within the tolerance. None = not determined.
    """
    results = {}
    for at in BACKBONE_ATOMS:
        true = true_offsets.get(at, 0.0)
        tol = REFINED_WEIGHTS[at]
        recovered = recovered_offsets.get(at)
        error = None if recovered is None else recovered - true
        results[at] = {
            "true": true,
            "recovered": recovered,
            "error": error,
            "scored": abs(true) > tol,
            "detected": error is not None and abs(true) > tol and abs(error) <= tol,
        }
    return results


def _common_cases(results):
    """Results of the (sequence, scenario, tier, atom) cases that every method
    except the zero baseline determined, so all methods share one denominator."""
    methods = {r["method"] for r in results} - {"zero"}
    by_case = {}
    for r in results:
        key = (r["sequence"], r["offset_scenario"], r["tier"], r["atom"])
        by_case.setdefault(key, []).append(r)
    common = []
    for rows in by_case.values():
        determined = {r["method"] for r in rows if r["error"] is not None}
        if methods <= determined:
            common.extend(rows)
    return common


def run_benchmark():
    """Run full benchmark across all sequences, offsets, and tiers.

    Tiers (following Reid Alderson's proposal):
    - Tier 1: pure random coil + offset only
    - Tier 2: + Gaussian noise (low and high)
    - Tier 3: + secondary structure perturbations (60% of residues perturbed)

    The tiers are ``TIERS``. Returns one dict per (sequence, scenario, tier,
    method, atom): the case and :func:`evaluate_recovery` of it.
    """
    all_results = []

    for seq_name, seq in SEQUENCES.items():
        logger.warning("Processing %s (len=%d)...", seq_name, len(seq))

        # Generate POTENCI predictions
        shifts_arr, mask, predshiftdct = generate_potenci_shifts(seq)

        for offset_name, offsets in OFFSET_SCENARIOS.items():
            for tier_name, noise_frac, ss_frac in TIERS:
                # one noise draw per case, so the cases are independent
                seed = zlib.crc32(f"{seq_name}|{offset_name}|{tier_name}".encode())
                corrupted = corrupt_shifts(
                    shifts_arr,
                    mask,
                    offsets,
                    noise_frac,
                    ss_frac,
                    rng=np.random.default_rng(seed),
                )

                # Run each method
                lacs_offsets = run_lacs(seq, corrupted, mask)
                trizod_global = run_trizod_global(corrupted, mask, predshiftdct)
                trizod_rolling = run_trizod_rolling(corrupted, mask, predshiftdct)

                for method_name, method_offsets in [
                    ("LACS", lacs_offsets),
                    ("CheZOD-global", trizod_global),
                    ("CheZOD-rolling", trizod_rolling),
                    ("zero", dict.fromkeys(BACKBONE_ATOMS, 0.0)),
                ]:
                    eval_result = evaluate_recovery(offsets, method_offsets)
                    for at, r in eval_result.items():
                        all_results.append(
                            {
                                "sequence": seq_name,
                                "seq_len": len(seq),
                                "offset_scenario": offset_name,
                                "tier": tier_name,
                                "method": method_name,
                                "atom": at,
                                **r,
                            }
                        )

    return all_results


def _mae_table(results, filter_key, filter_values, methods):
    """MAE (ppm) per method for each value of ``filter_key``."""
    lines = [
        "| Method | " + " | ".join(filter_values) + " |",
        "| ------ | " + " | ".join(["----:"] * len(filter_values)) + " |",
    ]
    for method in methods:
        row = f"| {method} |"
        for val in filter_values:
            errs = [
                abs(r["error"])
                for r in results
                if r["method"] == method and r[filter_key] == val
            ]
            row += f" {np.mean(errs):.3f} |" if errs else " N/A |"
        lines.append(row)
    return lines


def format_summary(results):
    """Create summary tables from benchmark results."""
    tiers = sorted({r["tier"] for r in results})
    methods = sorted({r["method"] for r in results} - {"zero"}) + ["zero"]
    atoms = BACKBONE_ATOMS
    common = _common_cases(results)

    lines = [
        "# Re-Referencing Benchmark Results",
        "",
        "Synthetic benchmark following Reid Alderson's approach (2026-04-01).",
        "",
        f"- {len(SEQUENCES)} test sequences (lengths "
        f"{min(len(s) for s in SEQUENCES.values())}-"
        f"{max(len(s) for s in SEQUENCES.values())})",
        f"- {len(OFFSET_SCENARIOS)} offset scenarios",
        f"- {len(tiers)} tiers:",
        "  - T1: pure random coil + offset",
        "  - T2: + Gaussian noise (low/high)",
        "  - T3: + secondary structure perturbations (helix + sheet, ±noise)",
        "- zero: no correction, the baseline every method has to beat",
        "",
        "MAE and recovery rates use only the cases every method determined "
        f"({len(common) // len(methods)} of "
        f"{len(results) // len(methods)} atom cases).",
        "",
    ]

    lines.extend(_coverage_table(results, methods, atoms))

    # --- MAE by method and atom type ---
    lines.extend(["", "## Mean Absolute Error (ppm) by atom type", ""])
    lines.extend(_mae_table(common, "atom", atoms, methods))

    # --- MAE by tier (key comparison: T1/T2 vs T3) ---
    lines.extend(["", "## Mean Absolute Error (ppm) by tier", ""])
    lines.append(
        "T3 tiers include secondary structure perturbations — the hardest test."
    )
    lines.append("")
    lines.extend(_mae_table(common, "tier", tiers, methods))
    lines.extend(_recovery_table(common, methods, atoms))
    lines.extend(_per_sequence_table(common, methods))
    return "\n".join(lines)


def _coverage_table(results, methods, atoms):
    """Share of the cases each method returned an offset for, per atom."""
    lines = ["## Coverage (share of cases with an offset)", ""]
    lines.append("| Method | " + " | ".join(atoms) + " |")
    lines.append("| ------ | " + " | ".join(["----:"] * len(atoms)) + " |")
    for method in methods:
        row = f"| {method} |"
        for at in atoms:
            rows = [r for r in results if r["method"] == method and r["atom"] == at]
            row += f" {np.mean([r['error'] is not None for r in rows]):.0%} |"
        lines.append(row)
    return lines


def _recovery_table(common, methods, atoms):
    """Share of the scored offsets each method recovered within the atom's
    POTENCI weight, per offset scenario and overall."""
    tol = ", ".join(f"{at} {REFINED_WEIGHTS[at]:.2f}" for at in atoms)
    lines = ["", "## Recovery rate by offset scenario", ""]
    lines.append(
        f"Share of offsets recovered to within the atom's POTENCI weight ({tol} "
        "ppm). Offsets no larger than that weight are not scored."
    )
    lines.append("")
    scenarios = list(OFFSET_SCENARIOS)
    lines.append("| Method | " + " | ".join(scenarios) + " | Overall |")
    lines.append(
        "| ------ | " + " | ".join(["----:"] * len(scenarios)) + " | ------: |"
    )
    for method in methods:
        scored = [r for r in common if r["method"] == method and r["scored"]]
        row = f"| {method} |"
        for scenario in scenarios:
            sr = [r for r in scored if r["offset_scenario"] == scenario]
            row += f" {np.mean([r['detected'] for r in sr]):.1%} |" if sr else " N/A |"
        rate = np.mean([r["detected"] for r in scored]) if scored else np.nan
        lines.append(row + f" {rate:.1%} |")
    return lines


def _per_sequence_table(common, methods):
    """MAE (ppm) per method for each test sequence."""
    lines = ["", "## Per-sequence MAE (ppm, common cases)", ""]
    lines.append("| Sequence | Len | " + " | ".join(methods) + " |")
    lines.append("| -------- | --: | " + " | ".join(["----:"] * len(methods)) + " |")
    for seq_name, seq in SEQUENCES.items():
        row = f"| {seq_name} | {len(seq)} |"
        for method in methods:
            errs = [
                abs(r["error"])
                for r in common
                if r["sequence"] == seq_name and r["method"] == method
            ]
            row += f" {np.mean(errs):.3f} |" if errs else " N/A |"
        lines.append(row)
    return lines


def main():
    """Run the benchmark and print (and with --output write) the report."""
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(
        description="Benchmark re-referencing methods with synthetic data"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write markdown report to this file",
    )
    args = parser.parse_args()

    results = run_benchmark()
    report = format_summary(results)
    print(report)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n")
        logger.warning("Report written to %s", args.output)


if __name__ == "__main__":
    main()
