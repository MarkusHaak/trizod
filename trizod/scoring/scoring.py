import logging
import warnings

import numpy as np
import pandas as pd
import scipy

import trizod.bmrb.bmrb as bmrb
from trizod.constants import BACKBONE_ATOMS, REFINED_WEIGHTS
from trizod.lacs import compute_lacs_offsets


def chi2_cdf_approx(rss, k):
    """The chi-squared CDF of ``rss`` at ``k`` degrees of freedom as a standard
    normal deviate (Canal 2005), the transform of the CheZOD program."""
    with np.errstate(divide="ignore", invalid="ignore"):
        # RuntimeWarnings expected: k can be 0
        result = (
            (
                ((rss / k) ** (1.0 / 6))
                - 0.50 * ((rss / k) ** (1.0 / 3))
                + 1.0 / 3 * ((rss / k) ** (1.0 / 2))
            )
            - (5.0 / 6 - 1.0 / 9 / k - 7.0 / 648 / (k**2) + 25.0 / 2187 / (k**3))
        ) / np.sqrt(1.0 / 18 / k + 1.0 / 162 / (k**2) - 37.0 / 11664 / (k**3))
    return result


def compare_to_predicted(predshiftdct, bbshifts_arr, bbshifts_mask):
    """Compute observed - predicted shift differences."""
    predshift_arr = np.zeros(shape=bbshifts_arr.shape)
    predshift_mask = np.full(shape=bbshifts_mask.shape, fill_value=False)
    for res, aa in predshiftdct:
        i = res - 1
        for j, atom_type in enumerate(BACKBONE_ATOMS):
            if (
                atom_type in predshiftdct[(res, aa)]
                and predshiftdct[(res, aa)][atom_type] is not None
            ):
                predshift_arr[i, j] = predshiftdct[(res, aa)][atom_type]
                predshift_mask[i, j] = True
    diff_arr = np.subtract(
        bbshifts_arr,
        predshift_arr,
        where=bbshifts_mask & predshift_mask,
        out=bbshifts_arr,
    )
    return diff_arr, BACKBONE_ATOMS, bbshifts_mask & predshift_mask


def compute_running_offsets(diff_arr, mask, min_AIC=999.0):
    weights = np.array([REFINED_WEIGHTS[atom_type] for atom_type in BACKBONE_ATOMS])
    weighted_diffs = diff_arr / weights
    df = pd.DataFrame(weighted_diffs).mask(~mask)
    # compute rolling standard deviation over detected shifts
    # (missing values are ignored and stretched by rolling window)
    per_atom_rolling_stds = []
    per_atom_rolling_offsets = []
    per_atom_rolling_stds_raw = []
    for i in range(
        7
    ):  # TODO: only the selected position would suffice for per_atom_rolling_stds
        roll = df[i].dropna().rolling(9, center=True)
        per_atom_rolling_stds.append(roll.std(ddof=0))
        per_atom_rolling_offsets.append(roll.mean())
        per_atom_rolling_stds_raw.append(
            np.sqrt(per_atom_rolling_stds[-1] ** 2 + per_atom_rolling_offsets[-1] ** 2)
        )
    rolling_stds = pd.concat(per_atom_rolling_stds, axis=1).reindex(
        pd.Index(list(range(len(diff_arr))))
    )
    rolling_offsets = pd.concat(per_atom_rolling_offsets, axis=1).reindex(
        pd.Index(list(range(len(diff_arr))))
    )
    rolling_stds_raw = pd.concat(per_atom_rolling_stds_raw, axis=1).reindex(
        pd.Index(list(range(len(diff_arr))))
    )
    # get index with the lowest mean rolling stddev
    # for which all atom types were detected anywhere in this sample
    mean_rolling_stds = (
        rolling_stds[rolling_stds.columns[mask.any(axis=0)]].dropna(axis=0).mean(axis=1)
    )
    try:
        best_idx = mean_rolling_stds.idxmin()
    except ValueError:
        return None  # still not found

    offset_dict = {}
    for col in rolling_stds.dropna(how="all", axis=1).columns:
        atom_type = BACKBONE_ATOMS[col]
        rolling_offset = rolling_offsets.loc[best_idx][col]
        std_raw = rolling_stds_raw.loc[best_idx][col]
        std_corrected = rolling_stds.loc[best_idx][col]
        # difference in Akaike's information criterion, 9 is width of window
        delta_AIC = np.log(std_raw / std_corrected) * 9 - 1
        logging.getLogger("trizod.scoring").info(
            f"minimum running average: {atom_type} {rolling_offset} {delta_AIC}"
        )
        if delta_AIC > min_AIC:
            logging.getLogger("trizod.scoring").info(
                f"using offset correction: {atom_type} {rolling_offset} {delta_AIC}"
            )
            offset_dict[atom_type] = rolling_offset
        else:
            logging.getLogger("trizod.scoring").info(
                f"rejecting offset correction due to low delta_AIC: {atom_type} {rolling_offset} {delta_AIC}"
            )

    return offset_dict


def compute_offsets(weighted_diffs, accepted_mask, min_AIC=999.0):
    atom_counts = np.sum(accepted_mask, axis=0)
    # RuntimeWarnings expected: accepted_mask can contain fully-False columns
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        new_offsets = np.nanmean(weighted_diffs, axis=0, where=accepted_mask)
        std_uncorrected = np.sqrt(
            np.nanmean(weighted_diffs**2, axis=0, where=accepted_mask)
        )
        std_corrected = np.nanstd(weighted_diffs, axis=0, where=accepted_mask)
        with np.errstate(divide="ignore"):
            # for atom_counts == 1, std_corrected is 0, resulting in inf delta_AIC;
            # not problematic since all offsets with atom_counts < 4 are rejected anyway
            delta_AIC = np.log(std_uncorrected / std_corrected) * atom_counts - 1
    reject_mask = (delta_AIC < min_AIC) | (atom_counts < 4)
    std_corrected[reject_mask] = std_uncorrected[reject_mask]
    new_offsets[reject_mask] = 0.0
    new_offsets = dict(zip(BACKBONE_ATOMS, new_offsets))
    return new_offsets


def get_outlier_mask(
    zscores_triplet, zscores, abs_weighted_diffs, mask, cdf_threshold=6.0
):
    atom_outliers = abs_weighted_diffs > cdf_threshold
    shift_counts = mask.sum(axis=1)
    final_outliers = (zscores > cdf_threshold) | (
        (zscores_triplet > cdf_threshold) & (zscores > 0.0) & (shift_counts > 0)
    )
    outlier_mask = mask & (
        np.bitwise_or(np.expand_dims(final_outliers, axis=1), atom_outliers)
    )
    return outlier_mask


def compute_weighted_diffs(diff_arr, mask, offset_dict=None):
    if offset_dict is None:
        offset_dict = {}
    weights = np.array([REFINED_WEIGHTS[atom_type] for atom_type in BACKBONE_ATOMS])
    offsets = np.array(
        [offset_dict.get(atom_type, 0.0) for atom_type in BACKBONE_ATOMS]
    )
    weighted_diffs = diff_arr / weights
    # 0 where nothing is compared: a shift without a prediction (Pro H) holds
    # its raw ppm value there and must not count (the CheZOD program skips it)
    abs_weighted_diffs = np.zeros_like(weighted_diffs)
    np.subtract(weighted_diffs, offsets, where=mask, out=abs_weighted_diffs)
    return weighted_diffs, np.abs(abs_weighted_diffs)


def compute_zscores(diffs, dof, mask):
    indices = np.where(np.any(mask, axis=1))
    first_idx, last_idx = indices[0][0], indices[0][-1]
    rss = (np.minimum(diffs, 4.0) ** 2).sum(axis=1)
    zscores = chi2_cdf_approx(rss, dof)
    zscores[:first_idx] = np.nan
    zscores[last_idx + 1 :] = np.nan
    return zscores


def compute_gscores(diffs, dof, mask, quotient=2.0, limit=4.0):
    indices = np.where(np.any(mask, axis=1))
    first_idx, last_idx = indices[0][0], indices[0][-1]

    if limit:
        p = np.prod(
            scipy.stats.norm.pdf(np.minimum(diffs, limit) / quotient)
            / scipy.stats.norm.pdf(0.0),
            axis=1,
        )
        with np.errstate(
            divide="ignore"
        ):  # zeros are to be expected; resulting NANs are ok
            p = p ** (1 / dof)
        minimum = scipy.stats.norm.pdf(limit / quotient) / scipy.stats.norm.pdf(0.0)
        p = (p - minimum) / (1.0 - minimum)
    else:
        p = np.prod(
            scipy.stats.norm.pdf(diffs / quotient) / scipy.stats.norm.pdf(0.0), axis=1
        )
        with np.errstate(
            divide="ignore"
        ):  # zeros are to be expected; resulting NANs are ok
            p = p ** (1 / dof)
    p[dof == 0] = np.nan
    p[:first_idx] = np.nan
    p[last_idx + 1 :] = np.nan
    return p


def convert_to_triplet_data(abs_weighted_diffs, mask):
    triplet_diffs = abs_weighted_diffs.copy()
    triplet_diffs[~mask] = 0.0
    triplet_diffs = np.column_stack(
        [
            np.pad(triplet_diffs, ((1, 1), (0, 0)))[2:],
            triplet_diffs,
            np.pad(triplet_diffs, ((1, 1), (0, 0)))[:-2],
        ]
    )
    triplet_dof = np.column_stack(
        [np.pad(mask, ((1, 1), (0, 0)))[2:], mask, np.pad(mask, ((1, 1), (0, 0)))[:-2]]
    ).sum(axis=1)
    return triplet_diffs, triplet_dof


# Atoms LACS computes offsets for. HB is intentionally absent — LACS uses
# Wishart random-coil tables that don't cover HB; POTENCI/AIC handles HB
# residual bias.
_LACS_ATOMS = ["C", "CA", "CB", "HA", "H", "N"]


def apply_lacs_correction(bbshifts_arr, bbshifts_mask, seq):
    """Run LACS on observed shifts; return (corrected_arr, offsets_dict, fitted).

    Args:
        bbshifts_arr: (N, 7) observed shift array, columns = BACKBONE_ATOMS.
        bbshifts_mask: (N, 7) boolean mask of populated entries.
        seq: 1-letter amino-acid sequence of length N.

    Returns:
        (corrected_arr, offsets_dict, fitted):
          corrected_arr is a copy of bbshifts_arr with per-atom LACS offsets
          subtracted (corrected_arr[:, j] = bbshifts_arr[:, j] - offsets[atom]).
          Atoms not covered by LACS (HB) are unchanged.
          offsets_dict has all 7 BACKBONE_ATOMS as keys; values are the LACS
          offset in ppm as fitted and applied (no size limit, N and HN
          included), or 0.0 if LACS returned None (no offset detected) or the
          atom is outside _LACS_ATOMS.
          fitted names the atoms LACS fitted an offset for, in BACKBONE_ATOMS
          order: their 0.0 is an estimate, that of the others a default.
    """
    n = len(seq)
    seq_nums = np.arange(1, n + 1)

    atom_col = {atom: i for i, atom in enumerate(BACKBONE_ATOMS)}

    obs_shifts = {}
    for atom in _LACS_ATOMS:
        col = atom_col[atom]
        arr = np.full(n, np.nan)
        valid = bbshifts_mask[:, col]
        arr[valid] = bbshifts_arr[valid, col]
        obs_shifts[atom] = arr

    raw_offsets = compute_lacs_offsets(seq, seq_nums, obs_shifts)

    corrected_arr = bbshifts_arr.copy()
    offsets_dict = dict.fromkeys(BACKBONE_ATOMS, 0.0)
    fitted = tuple(
        atom
        for atom in BACKBONE_ATOMS
        if atom in _LACS_ATOMS and raw_offsets.get(atom) is not None
    )
    for atom in fitted:
        col = atom_col[atom]
        valid = bbshifts_mask[:, col]
        corrected_arr[valid, col] -= raw_offsets[atom]
        offsets_dict[atom] = float(raw_offsets[atom])

    return corrected_arr, offsets_dict, fitted


def get_offset_corrected_shifts(seq, shifts, predshiftdct, rereference_mode="both"):
    """The weighted differences of one chain and the offsets that corrected
    them (the twelve values of the return statement), or None where no
    backbone shift can be read or compared.

    The last two values name the backbone atom types the scorer kept a value
    of and those LACS fitted an offset for (BACKBONE_ATOMS order): the offsets
    of the other atoms are 0.0 by default, not estimates.
    """
    ret = bmrb.get_valid_bbshifts(shifts, seq)
    if ret is None:
        logging.getLogger("trizod.scoring").error("retrieving backbone shifts failed")
        return
    bbshifts_arr, bbshifts_mask = ret
    kept_atoms = tuple(
        atom for atom, kept in zip(BACKBONE_ATOMS, bbshifts_mask.any(axis=0)) if kept
    )

    if rereference_mode in ("lacs", "both"):
        bbshifts_arr, lacs_offsets, lacs_fitted = apply_lacs_correction(
            bbshifts_arr, bbshifts_mask, seq
        )
    else:
        lacs_offsets, lacs_fitted = dict.fromkeys(BACKBONE_ATOMS, 0.0), ()

    diff_arr, _, cmp_mask = compare_to_predicted(
        predshiftdct, bbshifts_arr, bbshifts_mask
    )
    total_backbone_shifts = np.sum(cmp_mask)
    if total_backbone_shifts == 0:
        logging.getLogger("trizod.scoring").error("no comparable backbone shifts")
        return
    logging.getLogger("trizod.scoring").info(
        f"total number of backbone shifts: {total_backbone_shifts}"
    )

    offsets_initial = dict.fromkeys(BACKBONE_ATOMS, 0.0)
    weighted_diffs_initial, abs_weighted_diffs_initial = compute_weighted_diffs(
        diff_arr, cmp_mask, offsets_initial
    )

    if rereference_mode in ("none", "lacs"):
        outlier_mask_initial = np.zeros_like(cmp_mask)
        offsets_final = offsets_initial
        outlier_mask_final = outlier_mask_initial
        weighted_diffs_final, abs_weighted_diffs_final = (
            weighted_diffs_initial,
            abs_weighted_diffs_initial,
        )
    else:
        zscores_initial = compute_zscores(
            abs_weighted_diffs_initial, cmp_mask.sum(axis=1), cmp_mask
        )
        zscores_triplet_initial = compute_zscores(
            *convert_to_triplet_data(abs_weighted_diffs_initial, cmp_mask), cmp_mask
        )
        outlier_mask_initial = get_outlier_mask(
            zscores_triplet_initial,
            zscores_initial,
            abs_weighted_diffs_initial,
            cmp_mask,
            cdf_threshold=6.0,
        )
        new_offsets_initial = compute_offsets(
            weighted_diffs_initial, cmp_mask & ~outlier_mask_initial, min_AIC=6.0
        )
        mean_zscore_initial = np.nanmean(zscores_triplet_initial)
        offsets_final = new_offsets_initial
        outlier_mask_final = outlier_mask_initial

        offsets_running = compute_running_offsets(diff_arr, cmp_mask, min_AIC=6.0)
        if offsets_running is None:
            logging.getLogger("trizod.scoring").warning(
                "no running offset could be estimated"
            )
        elif np.any([v != 0.0 for v in offsets_running.values()]):
            weighted_diffs_corrected, abs_weighted_diffs_corrected = (
                compute_weighted_diffs(diff_arr, cmp_mask, offsets_running)
            )
            zscores_corrected = compute_zscores(
                abs_weighted_diffs_corrected, cmp_mask.sum(axis=1), cmp_mask
            )
            zscores_triplet_corrected = compute_zscores(
                *convert_to_triplet_data(abs_weighted_diffs_corrected, cmp_mask),
                cmp_mask,
            )
            mean_zscore_corrected = np.nanmean(zscores_triplet_corrected)
            if mean_zscore_initial >= mean_zscore_corrected:
                outlier_mask_corrected = get_outlier_mask(
                    zscores_triplet_corrected,
                    zscores_corrected,
                    abs_weighted_diffs_corrected,
                    cmp_mask,
                    cdf_threshold=6.0,
                )
                new_offsets_corrected = compute_offsets(
                    weighted_diffs_corrected,
                    cmp_mask & ~outlier_mask_corrected,
                    min_AIC=6.0,
                )
                offsets_final = new_offsets_corrected
                outlier_mask_final = outlier_mask_corrected

        weighted_diffs_final, abs_weighted_diffs_final = compute_weighted_diffs(
            diff_arr, cmp_mask, offsets_final
        )

    return (
        weighted_diffs_final,
        abs_weighted_diffs_final,
        cmp_mask,
        outlier_mask_final,
        offsets_final,
        weighted_diffs_initial,
        abs_weighted_diffs_initial,
        outlier_mask_initial,
        offsets_initial,
        lacs_offsets,
        kept_atoms,
        lacs_fitted,
    )


# --------------------------------------------------------------------------- #
# Deprecated pre-2026-04 names, kept for PeptoneBench, whose trizod_gscores.py
# imports compute_pscores and get_offset_corrected_wSCS from this module.
# --------------------------------------------------------------------------- #

#: Deprecated name of :func:`compute_gscores` (the same function).
compute_pscores = compute_gscores


def get_offset_corrected_wSCS(
    seq, shifts, predshiftdct, *, rereference_mode="potenci-only"
):
    """Deprecated: :func:`get_offset_corrected_shifts` under its old contract.

    Not a plain alias. The old function had no LACS step and returned nine
    values; the new one runs LACS by default (``"both"``) and appends the LACS
    offsets and what was measured, so a caller that unpacks nine would raise. This
    keeps both halves of the old contract -- POTENCI/AIC offset correction only
    (``"potenci-only"``) and nine values, or None on failure. Pass
    ``rereference_mode="both"`` for the current TriZOD default.
    """
    ret = get_offset_corrected_shifts(
        seq, shifts, predshiftdct, rereference_mode=rereference_mode
    )
    return None if ret is None else ret[:9]
