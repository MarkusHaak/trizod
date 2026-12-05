"""Z- and G-scores of a chain's backbone shifts, and the corrections before them.

The scores measure how far the observed backbone shifts lie from the POTENCI
random-coil predictions, in units of the per-atom ``REFINED_WEIGHTS`` (the
weighted differences). They follow the CheZOD program (Nielsen & Mulder 2016,
doi:10.3389/fmolb.2016.00004).

:func:`get_offset_corrected_shifts` prepares the weighted differences of one
chain:

1. LACS re-referencing of the observed shifts (:func:`apply_lacs_correction`;
   rereference modes "both" and "lacs").
2. Observed minus predicted (:func:`compare_to_predicted`), divided by the
   weights (:func:`compute_weighted_diffs`).
3. The POTENCI-based offset correction (modes "both" and "potenci-only"): per
   atom type, the mean weighted difference over the shifts that are not
   outliers, kept if the AIC accepts it (:func:`compute_offsets`). The
   outliers come from the Z-scores of the uncorrected differences or, where a
   9-residue running offset (:func:`compute_running_offsets`) does not raise
   the mean triplet Z-score, from those of the differences corrected by it.

The caller scores each residue together with its two neighbours
(:func:`convert_to_triplet_data`, :func:`compute_zscores`,
:func:`compute_gscores`).

``scripts/manuscript/make_numbers.py`` reads the AIC threshold (the
``min_AIC`` keyword arguments) and the minimum shift count of
:func:`compute_offsets` from the text of this file with regular expressions:
keep them literal numbers in the code.
"""

import logging
import warnings

import numpy as np
import pandas as pd
import scipy

from trizod.bmrb import bmrb
from trizod.constants import BACKBONE_ATOMS, REFINED_WEIGHTS
from trizod.lacs import compute_lacs_offsets

logger = logging.getLogger("trizod.scoring")

#: Width in residues of the running window of :func:`compute_running_offsets`.
_RUNNING_WINDOW = 9


def chi2_cdf_approx(rss, k):
    """The chi-squared CDF of ``rss`` at ``k`` degrees of freedom as a standard
    normal deviate (Canal 2005), the transform of the CheZOD program."""
    with np.errstate(divide="ignore", invalid="ignore"):
        # RuntimeWarnings expected: k can be 0
        return (
            (
                ((rss / k) ** (1.0 / 6))
                - 0.50 * ((rss / k) ** (1.0 / 3))
                + 1.0 / 3 * ((rss / k) ** (1.0 / 2))
            )
            - (5.0 / 6 - 1.0 / 9 / k - 7.0 / 648 / (k**2) + 25.0 / 2187 / (k**3))
        ) / np.sqrt(1.0 / 18 / k + 1.0 / 162 / (k**2) - 37.0 / 11664 / (k**3))


def compare_to_predicted(predshiftdct, bbshifts_arr, bbshifts_mask):
    """Compute observed - predicted shift differences.

    ``bbshifts_arr`` and ``bbshifts_mask`` hold the observed shifts in ppm,
    shape (n_residues, 7), columns ``BACKBONE_ATOMS``; ``predshiftdct`` is the
    output of ``potenci.get_pred_shifts`` (1-based residue numbers).

    Returns ``(diff_arr, BACKBONE_ATOMS, cmp_mask)``. ``cmp_mask`` marks the
    shifts that have both an observation and a prediction. ``diff_arr`` is
    ``bbshifts_arr`` itself, overwritten in place with the difference where
    ``cmp_mask`` is set; elsewhere it keeps the observed value.
    """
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
    """Per-atom offsets from a running mean of the weighted differences.

    For each atom type, a centred window over 9 consecutive observed shifts
    (stretched over the missing ones) gives a running mean and standard
    deviation of ``diff_arr / REFINED_WEIGHTS``. Among the residues on which a
    full window is centred for every atom type observed in the chain, the one
    with the lowest mean standard deviation is chosen. There, an atom's running
    mean is kept as its offset if the AIC difference log(rms / std) * 9 - 1
    exceeds ``min_AIC``.

    ``diff_arr`` (ppm) and ``mask`` have shape (n_residues, 7), columns
    ``BACKBONE_ATOMS``. Returns {atom: offset} for the kept atoms, the offsets
    in units of REFINED_WEIGHTS, or None if no residue qualifies.
    """
    weights = np.array([REFINED_WEIGHTS[atom_type] for atom_type in BACKBONE_ATOMS])
    weighted_diffs = diff_arr / weights
    df = pd.DataFrame(weighted_diffs).mask(~mask)
    # compute rolling standard deviation over detected shifts
    # (missing values are ignored and stretched by rolling window)
    per_atom_rolling_stds = []
    per_atom_rolling_offsets = []
    per_atom_rolling_stds_raw = []
    # TODO: only the selected position would suffice for per_atom_rolling_stds
    for i in range(len(BACKBONE_ATOMS)):
        roll = df[i].dropna().rolling(_RUNNING_WINDOW, center=True)
        per_atom_rolling_stds.append(roll.std(ddof=0))
        per_atom_rolling_offsets.append(roll.mean())
        per_atom_rolling_stds_raw.append(
            np.sqrt(per_atom_rolling_stds[-1] ** 2 + per_atom_rolling_offsets[-1] ** 2)
        )
    residues = pd.Index(list(range(len(diff_arr))))
    rolling_stds = pd.concat(per_atom_rolling_stds, axis=1).reindex(residues)
    rolling_offsets = pd.concat(per_atom_rolling_offsets, axis=1).reindex(residues)
    rolling_stds_raw = pd.concat(per_atom_rolling_stds_raw, axis=1).reindex(residues)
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
        # difference in Akaike's information criterion over the window
        delta_AIC = np.log(std_raw / std_corrected) * _RUNNING_WINDOW - 1
        logger.info(
            "minimum running average: %s %s %s", atom_type, rolling_offset, delta_AIC
        )
        if delta_AIC > min_AIC:
            logger.info(
                "using offset correction: %s %s %s",
                atom_type,
                rolling_offset,
                delta_AIC,
            )
            offset_dict[atom_type] = rolling_offset
        else:
            logger.info(
                "rejecting offset correction due to low delta_AIC: %s %s %s",
                atom_type,
                rolling_offset,
                delta_AIC,
            )

    return offset_dict


def compute_offsets(weighted_diffs, accepted_mask, min_AIC=999.0):
    """Per-atom offsets: the mean weighted difference over the shifts in
    ``accepted_mask`` (both of shape (n_residues, 7)).

    An offset is set to 0.0 where its AIC difference, log(rms / std) * n - 1
    over the n accepted shifts, is below ``min_AIC``, or where fewer than 4
    shifts are accepted. Returns {atom: offset} in ``BACKBONE_ATOMS`` order, in
    units of REFINED_WEIGHTS.
    """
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
    new_offsets[reject_mask] = 0.0
    return dict(zip(BACKBONE_ATOMS, new_offsets))


def get_outlier_mask(
    zscores_triplet, zscores, abs_weighted_diffs, mask, cdf_threshold=6.0
):
    """The shifts to leave out of the offset estimate, shape of ``mask``.

    A shift is an outlier if its absolute weighted difference exceeds
    ``cdf_threshold``, or if its residue's Z-score does, or if its residue's
    triplet Z-score does while the residue's own Z-score is positive and the
    residue has a shift. Only shifts in ``mask`` are marked.
    """
    atom_outliers = abs_weighted_diffs > cdf_threshold
    shift_counts = mask.sum(axis=1)
    final_outliers = (zscores > cdf_threshold) | (
        (zscores_triplet > cdf_threshold) & (zscores > 0.0) & (shift_counts > 0)
    )
    return mask & (np.bitwise_or(np.expand_dims(final_outliers, axis=1), atom_outliers))


def compute_weighted_diffs(diff_arr, mask, offset_dict=None):
    """``(weighted_diffs, abs_weighted_diffs)`` of the differences ``diff_arr``
    (ppm, shape (n_residues, 7), columns ``BACKBONE_ATOMS``).

    ``weighted_diffs`` is ``diff_arr / REFINED_WEIGHTS``, without offsets.
    ``abs_weighted_diffs`` is the absolute value of it minus the per-atom
    offsets of ``offset_dict`` (units of REFINED_WEIGHTS, 0 if absent) where
    ``mask`` is set, and 0 elsewhere.
    """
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
    """Z-score per residue: the chi-squared CDF of the row sum of
    min(diffs, 4)^2 at ``dof`` degrees of freedom, as a standard normal deviate
    (:func:`chi2_cdf_approx`).

    ``diffs``: absolute weighted differences, 0 where nothing is compared,
    shape (n_residues, n_shifts); ``dof``: shifts per row, shape
    (n_residues,). The score is NaN where ``dof`` is 0, and before the first
    and after the last residue with a shift in ``mask``.
    """
    indices = np.where(np.any(mask, axis=1))
    first_idx, last_idx = indices[0][0], indices[0][-1]
    rss = (np.minimum(diffs, 4.0) ** 2).sum(axis=1)
    zscores = chi2_cdf_approx(rss, dof)
    zscores[:first_idx] = np.nan
    zscores[last_idx + 1 :] = np.nan
    return zscores


def compute_gscores(diffs, dof, mask, quotient=2.0, limit=4.0):
    """G-score per residue: the geometric mean over the ``dof`` shifts of a row
    of exp(-(min(diffs, limit) / quotient)^2 / 2), rescaled so that 1 means
    every difference is 0 (random coil) and 0 means every difference reaches
    ``limit``. Without a ``limit`` (0 or None) the differences are not capped
    and the mean is not rescaled.

    ``diffs`` and ``dof`` as for :func:`compute_zscores`. The score is NaN where
    ``dof`` is 0, and before the first and after the last residue with a shift
    in ``mask``.
    """
    indices = np.where(np.any(mask, axis=1))
    first_idx, last_idx = indices[0][0], indices[0][-1]

    capped = np.minimum(diffs, limit) if limit else diffs
    p = np.prod(
        scipy.stats.norm.pdf(capped / quotient) / scipy.stats.norm.pdf(0.0), axis=1
    )
    # zeros are to be expected; resulting NANs are ok
    with np.errstate(divide="ignore"):
        p = p ** (1 / dof)
    if limit:
        minimum = scipy.stats.norm.pdf(limit / quotient) / scipy.stats.norm.pdf(0.0)
        p = (p - minimum) / (1.0 - minimum)
    p[dof == 0] = np.nan
    p[:first_idx] = np.nan
    p[last_idx + 1 :] = np.nan
    return p


def convert_to_triplet_data(abs_weighted_diffs, mask):
    """Each residue's differences side by side with those of its two
    neighbours.

    Returns ``(triplet_diffs, triplet_dof)``: shape (n_residues, 21), with 0
    for the shifts outside ``mask`` and beyond the chain ends, and the number
    of shifts in ``mask`` per triplet, shape (n_residues,).
    """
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


def _single_and_triplet_zscores(abs_weighted_diffs, cmp_mask):
    """Z-scores of each residue alone and of its triplet."""
    zscores = compute_zscores(abs_weighted_diffs, cmp_mask.sum(axis=1), cmp_mask)
    zscores_triplet = compute_zscores(
        *convert_to_triplet_data(abs_weighted_diffs, cmp_mask), cmp_mask
    )
    return zscores, zscores_triplet


def _offsets_without_outliers(
    weighted_diffs, abs_weighted_diffs, zscores, zscores_triplet, cmp_mask
):
    """The outlier mask of these differences, and the offsets estimated from
    the shifts that are not outliers: ``(outlier_mask, offsets)``."""
    outlier_mask = get_outlier_mask(
        zscores_triplet,
        zscores,
        abs_weighted_diffs,
        cmp_mask,
        cdf_threshold=6.0,
    )
    offsets = compute_offsets(weighted_diffs, cmp_mask & ~outlier_mask, min_AIC=6.0)
    return outlier_mask, offsets


def get_offset_corrected_shifts(seq, shifts, predshiftdct, rereference_mode="both"):
    """The weighted differences of one chain and the offsets that corrected
    them (the twelve values of the return statement), or None where no
    backbone shift can be read or compared.

    The arrays have shape (n_residues, 7), columns ``BACKBONE_ATOMS``; the
    offsets are {atom: offset} dicts. In order:

    0. the weighted differences (:func:`compute_weighted_diffs`), no offset
       subtracted;
    1. their absolute values after the final POTENCI-based offsets;
    2. the comparison mask, observed and predicted;
    3. the final outlier mask;
    4. the final POTENCI-based offsets, in units of REFINED_WEIGHTS;
    5. to 8. values 0, 1, 3 and 4 without POTENCI-based offsets (all 0.0),
       the outliers from the Z-scores of the uncorrected differences;
    9. the LACS offsets in ppm (:func:`apply_lacs_correction`);
    10. the backbone atom types the scorer kept a value of, and
    11. those LACS fitted an offset for (both in BACKBONE_ATOMS order): the
        offsets of the other atoms are 0.0 by default, not estimates.

    In modes "none" and "lacs" no outlier is marked, and values 0, 1, 3 and 4
    are the very objects of values 5 to 8.
    """
    ret = bmrb.get_valid_bbshifts(shifts, seq)
    if ret is None:
        logger.error("retrieving backbone shifts failed")
        return None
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
        logger.error("no comparable backbone shifts")
        return None
    logger.info("total number of backbone shifts: %s", total_backbone_shifts)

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
        zscores_initial, zscores_triplet_initial = _single_and_triplet_zscores(
            abs_weighted_diffs_initial, cmp_mask
        )
        outlier_mask_initial, new_offsets_initial = _offsets_without_outliers(
            weighted_diffs_initial,
            abs_weighted_diffs_initial,
            zscores_initial,
            zscores_triplet_initial,
            cmp_mask,
        )
        mean_zscore_initial = np.nanmean(zscores_triplet_initial)
        offsets_final = new_offsets_initial
        outlier_mask_final = outlier_mask_initial

        offsets_running = compute_running_offsets(diff_arr, cmp_mask, min_AIC=6.0)
        if offsets_running is None:
            logger.warning("no running offset could be estimated")
        elif np.any([v != 0.0 for v in offsets_running.values()]):
            weighted_diffs_corrected, abs_weighted_diffs_corrected = (
                compute_weighted_diffs(diff_arr, cmp_mask, offsets_running)
            )
            zscores_corrected, zscores_triplet_corrected = _single_and_triplet_zscores(
                abs_weighted_diffs_corrected, cmp_mask
            )
            mean_zscore_corrected = np.nanmean(zscores_triplet_corrected)
            if mean_zscore_initial >= mean_zscore_corrected:
                # outliers of the running-corrected differences, offsets of
                # the uncorrected ones (weighted_diffs carry no offset)
                outlier_mask_final, offsets_final = _offsets_without_outliers(
                    weighted_diffs_corrected,
                    abs_weighted_diffs_corrected,
                    zscores_corrected,
                    zscores_triplet_corrected,
                    cmp_mask,
                )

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
