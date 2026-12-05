"""POTENCI — random coil chemical shift prediction for proteins.

Adapted from https://github.com/protein-nmr/POTENCI (commit 17dd2e6, file
``potenci1_3.py``); docs/potenci.md lists what differs from upstream.
Original author: fmulder@chem.au.dk
Adapted by: markus.haak@tum.de & tobias.senoner@tum.de

Reference:
    Nielsen JT, Mulder FAA (2018) J Biomol NMR 70:141-165
    (doi:10.1007/s10858-018-0166-5)

The coefficient tables in ``data/`` are read once, at import. A prediction is
the centre shift of the residue, plus neighbour, temperature and pH
corrections.

Public API:
    get_pred_shifts(seq, temperature, pH, ion, ...) -> dict
    uses_ph_corr(pH) -> bool
    getpredshifts(...)  (deprecated name, kept for PeptoneBench)
"""

import csv
import logging
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.special import erfc

from trizod.potenci.constants import (
    COULOMB_KCAL_ANGSTROM,
    DEBYE_LENGTH_1M,
    DIELECTRIC_WATER,
    DISTANCE_SCALE,
    GAS_CONSTANT,
    JOULE_PER_KCAL,
    MIN_CHARGE_DISTANCE,
    PKA_FIT_CYCLES,
    PKA_WINDOW_HALF,
    REFERENCE_PKA,
)

logger = logging.getLogger("trizod.potenci")

# ── Constants ────────────────────────────────────────────────────────────

# The predicted atom types, in the order of trizod.constants.BACKBONE_ATOMS.
# Not imported from there: potenci_cache_version() hashes trizod/potenci/ only,
# so everything a prediction depends on lives in this package.
BB_ATOMS = ["C", "CA", "CB", "HA", "H", "N", "HB"]

AA_STANDARD = "ACDEFGHIKLMNPQRSTVWY"

# Atom/residue combinations that have no prediction
_SKIP_ATOM_PAIRS = {("G", "CB"), ("G", "HB"), ("P", "H")}

# ── Data loading ─────────────────────────────────────────────────────────

_DATA_DIR = Path(__file__).resolve().parent / "data"


def _load_csv(filename):
    """Load a CSV file from the data directory."""
    filepath = _DATA_DIR / filename
    with filepath.open() as f:
        return list(csv.DictReader(f))


def _load_center_shifts():
    """``centshifts.csv`` as {aa: {atom: ppm}}; None where the residue has no
    such atom."""
    result = {}
    for row in _load_csv("centshifts.csv"):
        aa = row["aa"]
        result[aa] = {}
        for atom in BB_ATOMS:
            val = row[atom]
            result[aa][atom] = None if val == "None" else float(val)
    return result


def _load_neighbor_corrs():
    """``neicorrs.csv`` and ``termcorrs.csv`` as {aa: {atom: [c0, c1, c2, c3]}}
    in ppm: the correction a neighbour at offset +2, +1, -1, -2 from the centre
    (``_NEI_OFFSETS``) adds. The virtual termini "n" and "c" can only stand at
    -2 and +2, so their other three entries are None."""
    result = {}
    for row in _load_csv("neicorrs.csv"):
        atom = row["atn"]
        aa = row["aa"]
        if aa not in result:
            result[aa] = {}
        result[aa][atom] = [float(row[f"c{j}"]) for j in range(4)]
    for row in _load_csv("termcorrs.csv"):
        atom = row["atn"]
        term = row["term"]
        val = float(row["value"])
        if term not in result:
            result[term] = {}
        if term == "n":
            result["n"][atom] = [None, None, None, val]
        elif term == "c":
            result["c"][atom] = [val, None, None, None]
    return result


def _load_temp_coeffs():
    """``tempcoeffs.csv`` as {atom: {aa: coefficient}}, in ppb/K."""
    rows = _load_csv("tempcoeffs.csv")
    headers = [k for k in rows[0] if k != "aa"]
    result = {}
    for atom in headers:
        result[atom] = {}
    for row in rows:
        aa = row["aa"]
        for atom in headers:
            result[atom][aa] = float(row[atom])
    return result


def _load_comb_devs():
    """``combdevs.csv`` as {atom: {segment: ((neighbour offset, centre group,
    neighbour group), ppm)}}: the non-additive corrections of
    :func:`pred_pent_shift`."""
    result = {}
    for row in _load_csv("combdevs.csv"):
        atom = row["atn"]
        if atom not in result:
            result[atom] = {}
        segment = row["segment"]
        key = (int(row["neipos"]), row["centgroup"], row["neigroup"])
        result[atom][segment] = key, float(row["value"])
    return result


def _load_ph_shifts():
    """``phshifts.csv`` as {residue: {atom: ppm}}, the shift difference
    between the two protonation states of a titratable residue. Where the table
    gives them, the differences of the preceding and the succeeding residue are
    stored under residue + "p" and residue + "s" (e.g. "Hp", "Hs")."""
    rows = _load_csv("phshifts.csv")
    result = {}
    for row in rows:
        res_name = row["resn"]
        atom = row["atn"]
        shift_delta = float(row["shd"])
        if res_name not in result:
            result[res_name] = {}
        result[res_name][atom] = shift_delta
        prev_nei = row["prev_nei"]
        succ_nei = row["succ_nei"]
        if prev_nei and succ_nei:
            for nei_side, nei_val in enumerate([prev_nei, succ_nei]):
                neighbor_key = res_name + "ps"[nei_side]
                if neighbor_key not in result:
                    result[neighbor_key] = {}
                result[neighbor_key][atom] = float(nei_val)
    return result


# Module-level caches (loaded once at import time)
TEMP_CORRS = _load_temp_coeffs()
CENTER_SHIFTS = _load_center_shifts()
NEIGHBOR_CORRS = _load_neighbor_corrs()
COMB_CORRS = _load_comb_devs()
PH_SHIFTS = _load_ph_shifts()

# Amino acid → group lookup for combination corrections in pred_pent_shift():
# G, P, aromatic "r", aliphatic "a", positive "+", negative "-"; every other
# residue, the virtual termini included, falls into group "p".
_AA_GROUP = {}
for _group_aas, _group_label in zip(["G", "P", "FYW", "LIVMCA", "KR", "DE"], "GPra+-"):
    for _aa in _group_aas:
        _AA_GROUP[_aa] = _group_label

# Neighbor position offsets relative to center (index 2) of pentamer
_NEI_OFFSETS = [2, 1, -1, -2]

# Pre-compute binary tuples and outer-product matrices for pKa calculation.
# Window size ranges from 0..5; used as sliding window in calc_pkas_from_seq.
# _ALL_TUPLES[w] lists the 2**w protonation states of a window of w sites
# (one row of 0/1 per state), _OUTER_MATRICES[w] the outer product of each.
_OUTER_MATRICES = []
_ALL_TUPLES = []
for _window_size in range(6):
    _tuples = np.array(
        [
            [int(c) for c in np.binary_repr(i, _window_size)]
            for i in range(2**_window_size)
        ]
    )
    _OUTER_MATRICES.append(np.array([np.outer(c, c) for c in _tuples]))
    _ALL_TUPLES.append(_tuples)


# ── Shift prediction helpers ─────────────────────────────────────────────


def _get_temp_corr(aa, atom, temperature):
    """Temperature correction in ppm of ``atom`` of residue ``aa`` at
    ``temperature`` K, linear in the difference to 298 K."""
    return TEMP_CORRS[atom][aa] / 1000 * (temperature - 298)


def pred_pent_shift(pentamer, atom):
    """Random-coil shift in ppm of ``atom`` of the centre residue of
    ``pentamer`` (five one-letter codes; "n" and "c" stand for the virtual
    termini), before the temperature and pH corrections: the centre shift plus
    the neighbour and combination corrections."""
    center_aa = pentamer[2]
    shift = CENTER_SHIFTS[center_aa][atom]
    for offset_idx in range(4):
        neighbor_aa = pentamer[2 + _NEI_OFFSETS[offset_idx]]
        if neighbor_aa in NEIGHBOR_CORRS:
            shift += NEIGHBOR_CORRS[neighbor_aa][atom][offset_idx]
    group_str = "".join(_AA_GROUP.get(pentamer[pos], "p") for pos in range(5))
    center_group = group_str[2]
    for segment in COMB_CORRS[atom]:
        key, comb_value = COMB_CORRS[atom][segment]
        nei_pos, expected_center, nei_group = key
        if (
            expected_center == center_group
            and group_str[2 + nei_pos] == nei_group
            and ((center_group, nei_group) != ("p", "p") or pentamer[2] in "ST")
        ):
            # pp combination only used when center is Ser or Thr
            shift += comb_value
    return shift


def _build_pentamer(seq, pos):
    """The triplet and the five-residue window around the interior residue
    ``seq[pos]`` (0-based, 1 <= pos <= len(seq) - 2). Where the window reaches
    past the chain, a virtual terminus "n" or "c" fills the position."""
    triplet = seq[pos - 1] + seq[pos] + seq[pos + 1]
    if pos == 1 and pos == len(seq) - 2:
        return triplet, "n" + triplet + "c"
    if pos == 1:
        return triplet, "n" + triplet + seq[pos + 2]
    if pos == len(seq) - 2:
        return triplet, seq[pos - 2] + triplet + "c"
    return triplet, seq[pos - 2] + triplet + seq[pos + 2]


# ── pKa prediction (Debye-Hückel + iterative fitting) ───────────────────


def _titration_fraction(pH, pK, nH):
    """Protonated fraction of a site with ``pK`` and Hill coefficient ``nH``
    at ``pH`` (Henderson-Hasselbalch with Hill coefficient); also the model
    function of the curve_fit in :func:`calc_pkas_from_seq`."""
    with np.errstate(over="ignore"):
        return 1.0 - 1.0 / ((10 ** (nH * (pK - pH))) + 1.0)


def _debye_huckel_W(distances, Ion=0.1):
    """Screened electrostatic interaction energy in kcal/mol of two unit
    charges ``distances`` Å apart (any shape) in water at ionic strength
    ``Ion`` M (Debye-Hückel model, as upstream POTENCI)."""
    kappa = np.sqrt(Ion) / DEBYE_LENGTH_1M
    scaled_dist = kappa.astype(np.float64) * distances.astype(np.float64) / np.sqrt(6)
    prefactor = COULOMB_KCAL_ANGSTROM * np.sqrt(6 / np.pi)
    erfc_val = erfc(scaled_dist)
    sqrt_pi_x = np.sqrt(np.pi) * scaled_dist

    dielectric_r = DIELECTRIC_WATER * distances
    # Log-space to avoid overflow: exp(x²)/(ε*r) = exp(x² - log(ε*r))
    exp_term = np.exp((scaled_dist**2) - np.log(dielectric_r))
    exp_term = np.nan_to_num(exp_term)
    return prefactor * (
        (1 / dielectric_r) - np.nan_to_num(exp_term * sqrt_pi_x * erfc_val)
    )


def _w_to_logp(energy, T=293.15):
    """Convert an interaction energy in kcal/mol at ``T`` K to a shift in
    log10 units (pKa units)."""
    return energy * JOULE_PER_KCAL / (GAS_CONSTANT * T * np.log(10))


def _small_matrix_limits(res_idx, half_window, n_sites):
    """1-based, inclusive first and last site of the sliding window around
    site ``res_idx`` (1-based) of ``n_sites``, shifted inwards at the ends so
    that it keeps its full width where it can."""
    left = max(1, res_idx - half_window)
    right = min(left + 2 * half_window, n_sites)
    if right == n_sites:
        left = max(1, right - 2 * half_window)
    return (left, right)


def _small_matrix_pos(res_idx, half_window, n_sites):
    """1-based position of site ``res_idx`` within its sliding window
    (:func:`_small_matrix_limits`)."""
    pos = half_window + 1
    if res_idx < half_window + 1:
        pos = res_idx
    if res_idx > n_sites - half_window:
        pos = min(n_sites, 2 * half_window + 1) - (n_sites - res_idx)
    return pos


def calc_pkas_from_seq(seq=None, T=293.15, Ion=0.1):
    """Iteratively predict pKa values for titratable residues in a sequence.

    The titratable sites (the keys of REFERENCE_PKA) interact through
    :func:`_debye_huckel_W`, at a distance estimated from their sequence
    separation as MIN_CHARGE_DISTANCE + sqrt(|i - j|) * DISTANCE_SCALE Å. In
    each of PKA_FIT_CYCLES cycles, the titration curve of every site is
    computed over the protonation states of its window of up to
    2 * PKA_WINDOW_HALF + 1 sites, with the sites outside the window at their
    current titration: in the first cycle the curves of the reference pKa
    values, later the previous cycle's curves, or this cycle's for the sites
    already computed in it. A Hill curve is then fitted to each curve.

    Parameters:
        seq: one-letter sequence with the virtual termini, "n" + chain + "c"
        T: temperature in K
        Ion: ionic strength in M

    Returns:
        dict[index -> (pKa, nH, residue letter)] of the last cycle's fits. The
        index is the site's position in ``seq`` minus 1, i.e. 0-based in the
        chain without "n": -1 for the N-terminus, len(chain) for the
        C-terminus.
    """
    ph_values = np.arange(1.99, 10.01, 0.15)  # 54 values, 1.99 to 9.94

    titratable_pos = np.array([i for i in range(len(seq)) if seq[i] in REFERENCE_PKA])
    n_sites = titratable_pos.shape[0]
    identity = np.diag(np.ones(n_sites))
    sites = "".join([seq[i] for i in titratable_pos])
    neg_indices = np.array([i for i in range(len(sites)) if sites[i] in "DEYc"])
    seq_separations = np.array(
        [abs(titratable_pos - titratable_pos[i]) for i in range(n_sites)]
    )
    distances = MIN_CHARGE_DISTANCE + np.sqrt(seq_separations) * DISTANCE_SCALE

    w_energies = _debye_huckel_W(distances, Ion)
    w_energies[identity == 1] = 0

    log_interactions = _w_to_logp(w_energies, T) / 2

    base_charges = np.zeros(n_sites)
    if len(neg_indices):
        base_charges[neg_indices] = -1

    pka_initial = np.array([REFERENCE_PKA[residue] for residue in sites])
    # Hill coefficient of the first cycle's curves, and start of every fit
    hill_initial = np.array([0.9 for _ in sites])

    titration = np.zeros((n_sites, len(ph_values)))

    window_size = min(2 * PKA_WINDOW_HALF + 1, len(titratable_pos))
    tuples = _ALL_TUPLES[window_size]
    outer_mats = _OUTER_MATRICES[window_size]

    for _cycle in range(PKA_FIT_CYCLES):
        if _cycle == 0:
            prev_fractions = np.array(
                [
                    [
                        _titration_fraction(
                            ph_values[ph_idx],
                            pka_initial[site_idx],
                            hill_initial[site_idx],
                        )
                        for site_idx in range(n_sites)
                    ]
                    for ph_idx in range(len(ph_values))
                ]
            )
        else:
            prev_fractions = titration.transpose()

        for res_idx in range(1, n_sites + 1):
            (left, right) = _small_matrix_limits(res_idx, PKA_WINDOW_HALF, n_sites)
            window_pos = _small_matrix_pos(res_idx, PKA_WINDOW_HALF, n_sites)
            fraction = prev_fractions.copy()
            fraction[:, left - 1 : right] = 0
            charges = fraction + base_charges
            interaction_diag = 2 * (
                log_interactions * np.expand_dims(charges, axis=1)
            ).sum(axis=-1)
            interaction_diag = np.expand_dims(interaction_diag, 1) * identity
            g_matrix_full = (
                log_interactions
                + interaction_diag
                + np.expand_dims(ph_values, (1, 2)) * identity
                - np.diag(pka_initial)
            )
            g_matrix = g_matrix_full[:, left - 1 : right, left - 1 : right]

            boltzmann = 10 ** -(np.expand_dims(g_matrix, axis=1) * outer_mats).sum(
                axis=(2, 3)
            )
            boltzmann_total = boltzmann.sum(axis=-1)
            boltzmann_selected = boltzmann[:, (tuples[:, window_pos - 1] == 1)].sum(
                axis=-1
            )
            titration[res_idx - 1] = boltzmann_selected / boltzmann_total
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            fit_results = np.array(
                [
                    curve_fit(
                        _titration_fraction,
                        ph_values,
                        titration[site_idx],
                        [pka_initial[site_idx], hill_initial[site_idx]],
                        maxfev=5000,
                    )[0]
                    for site_idx in range(len(pka_initial))
                ]
            )
        (pKs, nHs) = fit_results.transpose()

    result = {}
    for site_idx, seq_pos in enumerate(titratable_pos):
        result[seq_pos - 1] = (pKs[site_idx], nHs[site_idx], seq[seq_pos])

    return result


# ── pH corrections ───────────────────────────────────────────────────────


def _get_ph_corrs(seq, temperature, pH, ion):
    """Compute pH-dependent chemical shift corrections.

    Returns dict[atom_type -> dict[residue_index -> [residue_name, delta_shift]]]
    with the 0-based index into ``seq`` and the correction in ppm, to be
    subtracted from the predicted shift. ``residue_name`` is None for a residue
    that is corrected only as the neighbour of a titratable one.
    """
    Ion = max(0.0001, ion)
    pka_dict = calc_pkas_from_seq("n" + seq + "c", temperature, Ion)

    corrections = {}
    for res_idx in pka_dict:
        pKa, nH, res = pka_dict[res_idx]
        if res in "nc":
            continue  # terminal residues: no correction (yet)

        frac = _titration_fraction(pH, pKa, nH)
        frac_ref = _titration_fraction(7.0, REFERENCE_PKA[res], nH)

        for atom in BB_ATOMS:
            if atom not in corrections:
                corrections[atom] = {}
            if atom not in PH_SHIFTS[res]:
                continue
            delta = PH_SHIFTS[res][atom]
            delta_jump = frac * delta - frac_ref * delta
            if res_idx not in corrections[atom]:
                corrections[atom][res_idx] = [res, delta_jump]
            else:
                corrections[atom][res_idx][0] = res
                corrections[atom][res_idx][1] += delta_jump

            # Neighbor effects (preceding and succeeding residues)
            if res + "p" in PH_SHIFTS and atom in PH_SHIFTS[res + "p"]:
                for nei_side in range(2):
                    neighbor_idx = res_idx + 2 * nei_side - 1
                    neighbor_key = res + "ps"[nei_side]
                    neighbor_delta = PH_SHIFTS[neighbor_key][atom]
                    neighbor_jump = frac * neighbor_delta - frac_ref * neighbor_delta
                    if neighbor_idx not in corrections[atom]:
                        corrections[atom][neighbor_idx] = [None, neighbor_jump]
                    else:
                        corrections[atom][neighbor_idx][1] += neighbor_jump
    return corrections


# ── Public API ───────────────────────────────────────────────────────────


def uses_ph_corr(pH):
    """Whether the TriZOD scorer applies the pH correction at this pH.

    Not at exactly 7.0, like upstream POTENCI (6.99 to 7.01), although the
    correction is not zero there (docs/potenci.md). The rule lives in this
    package so that the POTENCI and scoring cache versions, which hash it,
    change with it.
    """
    return pH != 7.0


def get_pred_shifts(seq, temperature, pH, ion, use_ph_corr=True):
    """Predict random coil chemical shifts for a protein sequence.

    Parameters:
        seq: protein sequence (single-letter amino acids)
        temperature: in Kelvin (e.g. 298.0)
        pH: sample pH (e.g. 7.0)
        ion: ionic strength in M (e.g. 0.1)
        use_ph_corr: apply pH-dependent corrections. The TriZOD pipeline
            passes :func:`uses_ph_corr` of the pH: False at pH 7.0.

    Returns:
        dict[(residue_num, aa_letter)] -> dict[atom_type -> shift_value]

        ``residue_num`` is 1-based, the shifts are in ppm. The first and the
        last residue and every residue outside the 20 standard amino acids get
        no entry. Gly has no CB and HB, Pro no H; HB gets no temperature
        correction.
    """
    ph_corrs = _get_ph_corrs(seq, temperature, pH, ion) if use_ph_corr else {}

    shift_dict = {}
    for pos in range(1, len(seq) - 1):
        if seq[pos] not in AA_STANDARD:
            continue
        triplet, pentamer = _build_pentamer(seq, pos)
        shift_dict[(pos + 1, seq[pos])] = {}
        for atom in BB_ATOMS:
            if (triplet[1], atom) in _SKIP_ATOM_PAIRS:
                continue
            shift = pred_pent_shift(pentamer, atom)
            if shift is None:
                continue
            if atom != "HB":
                shift += _get_temp_corr(triplet[1], atom, temperature)
            if atom in ph_corrs and pos in ph_corrs[atom]:
                ph_data = ph_corrs[atom][pos]
                corr_res = ph_data[0]
                if seq[pos] in "CDEHRKY" and corr_res != seq[pos]:
                    logger.warning(
                        "residue mismatch: %s,%s,%s,%s,%s",
                        corr_res,
                        seq[pos],
                        pos,
                        ph_data,
                        atom,
                    )
                ph_corr = ph_data[1]
                if abs(ph_corr) < 9.9:
                    shift -= ph_corr
            shift_dict[(pos + 1, seq[pos])][atom] = shift
    return shift_dict


def getpredshifts(
    seq,
    temperature,
    pH,
    ion,
    usephcor=True,
    pkacsvfile=None,  # noqa: ARG001  upstream POTENCI signature, ignored
    identifier="",  # noqa: ARG001  upstream POTENCI signature, ignored
):
    """Deprecated pre-2026-04 name of :func:`get_pred_shifts`, with the upstream
    POTENCI signature. Kept for PeptoneBench (trizod_gscores.py and nmrcs.py
    import it from here). ``pkacsvfile`` and ``identifier`` are ignored: the
    pKa values are always computed."""
    return get_pred_shifts(seq, temperature, pH, ion, use_ph_corr=usephcor)
