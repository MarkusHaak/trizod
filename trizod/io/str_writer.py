"""Emit re-referenced backbone shifts as NMR-STAR text (.str files).

The shift saveframe uses the NMR-STAR 3 dictionary's tags (prefix
``_Assigned_chem_shift_list``), with every tag the dictionary does not allow
to be null in that saveframe and its ``_Atom_chem_shift`` loop, so NMR-STAR
tools read it. The ``trizod_rereferencing`` saveframe holds the
offsets and is no dictionary category, and the file has no entry, entity or
sample saveframes: it is NMR-STAR syntax with its own layout, not a complete
NMR-STAR 3 entry.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pynmrstar

from trizod.constants import AA1TO3, BACKBONE_ATOMS
from trizod.offsets import sigma_to_ppm, total_offset_ppm

_AMBIGUITY_NOT_SET = "."

#: NMR-STAR null. Written for an atom whose offset was never determined or was
#: rejected by ``--max-offset``, which is NOT the same statement as a measured
#: offset of 0.000000.
_NULL = "."

#: ``_Atom_chem_shift.Atom_isotope_number`` per ``Atom_type``.
_ISOTOPE = {"H": "1", "C": "13", "N": "15"}


def _fmt(value):
    """``f"{value:.6f}"``, or the NMR-STAR null when there is no value."""
    return _NULL if value is None else f"{value:.6f}"


def _atom_type_for(atom_id):
    """Return the NMR-STAR Atom_type prefix for a given backbone atom_id."""
    if atom_id.startswith("H"):
        return "H"
    if atom_id.startswith("N"):
        return "N"
    return "C"


def _id(value):
    """A source ID as written, or the NMR-STAR null when it is not known."""
    return _NULL if value is None or str(value) == "" else str(value)


def write_rereferenced_str(
    out_path: Path | str,
    entry_id: str,
    seq: str,
    bbshifts_arr: npt.NDArray[np.float64],
    bbshifts_mask: npt.NDArray[np.bool_],
    lacs_offsets_ppm: Mapping[str, float | None],
    potenci_residual_offsets_sigma: Mapping[str, float | None],
    rereference_mode: str,
    pipeline_version: str,
    *,
    entity_assembly_id: str | None = None,
    entity_id: str | None = None,
    shift_list_id: str | None = None,
    sample_condition_list_id: str | None = None,
    chem_shift_reference_id: str | None = None,
) -> None:
    """Write the re-referenced backbone shifts of one chain as NMR-STAR text.

    Args:
        out_path: destination file (Path or str). Parent directory is created.
        entry_id: BMRB entry id, used in the saveframe identifier and metadata.
        seq: one-letter amino-acid sequence (length N).
        bbshifts_arr: (N, len(BACKBONE_ATOMS)) corrected shifts (already
            LACS-corrected if rereference_mode applied LACS).
        bbshifts_mask: (N, len(BACKBONE_ATOMS)) boolean mask.
        lacs_offsets_ppm: dict atom -> ppm, i.e. the `lacs_off_<atom>_ppm`
            columns. LACS offsets are subtracted from the raw shift array, so
            they are genuine ppm. A `None` value (or a missing key) is written
            as the NMR-STAR null `.`, never as 0.000000: an offset that was
            never determined, or was rejected by `--max-offset`, is not a
            measurement of zero.
        potenci_residual_offsets_sigma: dict atom -> sigma units, i.e. the
            `off_<atom>_sigma` columns. `scoring.compute_offsets()` averages
            `diff_arr / REFINED_WEIGHTS`, so these are multiples of the
            per-atom POTENCI RMSD, NOT ppm. `None` is handled as above.
        rereference_mode: which mode produced the shifts; copied to metadata.
        pipeline_version: free-form string copied to metadata.
        entity_assembly_id, entity_id, shift_list_id, sample_condition_list_id,
        chem_shift_reference_id:
            the chain's IDs in the source BMRB entry, written to the
            dictionary tags that point back to it. An unknown one is written
            as the NMR-STAR null (the shift list ID as 1); the mandatory
            ``Entity_ID``, ``Sample_condition_list_ID`` and
            ``Chem_shift_reference_ID`` then fail an NMR-STAR validation.

    Three per-atom offset loops are written, and every tag names its unit:
    `LACS_offsets` (ppm), `POTENCI_residual_offsets` (sigma plus its ppm
    equivalent), and `Total_offsets` -- the ready-to-use ppm quantity from
    `offsets.total_offset_ppm()`, which is what a reader subtracts from a
    deposited shift to reproduce the shift TriZOD scored.
    """
    out_path = Path(out_path)
    entry = pynmrstar.Entry.from_scratch(f"bmr{entry_id}_rereferenced")
    list_id = "1" if shift_list_id in (None, "") else str(shift_list_id)
    entry.add_saveframe(
        _shift_saveframe(
            entry_id,
            seq,
            bbshifts_arr,
            bbshifts_mask,
            list_id,
            entity_assembly_id=_id(entity_assembly_id),
            entity_id=_id(entity_id),
            sample_condition_list_id=sample_condition_list_id,
            chem_shift_reference_id=chem_shift_reference_id,
        )
    )
    entry.add_saveframe(
        _rereferencing_saveframe(
            entry_id,
            lacs_offsets_ppm,
            potenci_residual_offsets_sigma,
            rereference_mode,
            pipeline_version,
        )
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    entry.write_to_file(str(out_path))


def _shift_saveframe(
    entry_id,
    seq,
    bbshifts_arr,
    bbshifts_mask,
    list_id,
    *,
    entity_assembly_id,
    entity_id,
    sample_condition_list_id,
    chem_shift_reference_id,
):
    """Saveframe 1: the chemical shifts, with the dictionary's tags.

    ``list_id``, ``entity_assembly_id`` and ``entity_id`` come as written;
    the other two IDs are written through :func:`_id`.
    """
    framecode = f"assigned_chem_shift_list_{list_id}"
    sf = pynmrstar.Saveframe.from_scratch(framecode, "_Assigned_chem_shift_list")
    sf.add_tag("Sf_category", "assigned_chemical_shifts")
    sf.add_tag("Sf_framecode", framecode)
    sf.add_tag("Entry_ID", str(entry_id))
    sf.add_tag("ID", list_id)
    sf.add_tag("Sample_condition_list_ID", _id(sample_condition_list_id))
    sf.add_tag("Chem_shift_reference_ID", _id(chem_shift_reference_id))
    sf.add_tag(
        "Details",
        "Backbone shifts re-referenced by TriZOD; the offsets are in "
        "save_trizod_rereferencing_info.",
    )
    sf.add_loop(
        _atom_chem_shift_loop(
            entry_id,
            seq,
            bbshifts_arr,
            bbshifts_mask,
            list_id,
            entity_assembly_id,
            entity_id,
        )
    )
    return sf


def _atom_chem_shift_loop(
    entry_id, seq, bbshifts_arr, bbshifts_mask, list_id, entity_assembly_id, entity_id
):
    """The ``_Atom_chem_shift`` loop: one row per unmasked backbone shift of a
    canonical residue, in sequence then ``BACKBONE_ATOMS`` order."""
    loop = pynmrstar.Loop.from_scratch("_Atom_chem_shift")
    loop.add_tag(
        [
            "ID",
            "Entity_assembly_ID",
            "Entity_ID",
            "Comp_index_ID",
            "Seq_ID",
            "Comp_ID",
            "Atom_ID",
            "Atom_type",
            "Atom_isotope_number",
            "Val",
            "Val_err",
            "Ambiguity_code",
            "Entry_ID",
            "Assigned_chem_shift_list_ID",
        ]
    )

    row_id = 0
    for i, aa1 in enumerate(seq):
        if aa1 not in AA1TO3:
            continue
        comp_id = AA1TO3[aa1]
        for j, atom in enumerate(BACKBONE_ATOMS):
            if not bbshifts_mask[i, j]:
                continue
            row_id += 1
            atom_type = _atom_type_for(atom)
            loop.add_data(
                [
                    str(row_id),
                    entity_assembly_id,
                    entity_id,
                    str(i + 1),  # Comp_index_ID: the position in the sequence
                    str(i + 1),
                    comp_id,
                    atom,
                    atom_type,
                    _ISOTOPE[atom_type],
                    f"{bbshifts_arr[i, j]:.4f}",
                    _NULL,  # Val_err: the shift array carries no error
                    _AMBIGUITY_NOT_SET,
                    str(entry_id),
                    list_id,
                ]
            )
    return loop


def _offset_loop(category, tags):
    """An empty per-atom offset loop of the TriZOD saveframe."""
    loop = pynmrstar.Loop.from_scratch(category)
    loop.set_category(category)
    loop.add_tag(tags)
    return loop


def _rereferencing_saveframe(
    entry_id,
    lacs_offsets_ppm,
    potenci_residual_offsets_sigma,
    rereference_mode,
    pipeline_version,
):
    """Saveframe 2: the TriZOD re-referencing metadata and per-atom offsets."""
    aux = pynmrstar.Saveframe.from_scratch(
        "trizod_rereferencing_info", "trizod_rereferencing"
    )
    aux.add_tag("Sf_category", "trizod_rereferencing")
    aux.add_tag("Sf_framecode", "trizod_rereferencing_info")
    aux.add_tag("Source_BMRB_id", entry_id)
    aux.add_tag("Pipeline_version", pipeline_version)
    aux.add_tag("Re_referencing_mode", rereference_mode)

    # `Offset_ppm` is the right tag name here and only here: LACS offsets are
    # subtracted from the raw ppm shift array, so the number really is ppm.
    lacs_loop = _offset_loop("LACS_offsets", ["Atom_ID", "Offset_ppm"])
    for atom in BACKBONE_ATOMS:
        lacs_loop.add_data([atom, _fmt(lacs_offsets_ppm.get(atom))])
    aux.add_loop(lacs_loop)

    # The POTENCI/AIC offsets come in as sigma units (see the docstring of
    # write_rereferenced_str). Feeding them to a bare `Offset_ppm` tag -- as
    # this loop once did -- is the unit error the whole column rename exists to
    # prevent, so the sigma value gets a tag that says sigma and the ppm
    # equivalent is written alongside.
    potenci_loop = _offset_loop(
        "POTENCI_residual_offsets", ["Atom_ID", "Offset_sigma", "Offset_ppm"]
    )
    for atom in BACKBONE_ATOMS:
        offset_sigma = potenci_residual_offsets_sigma.get(atom)
        offset_ppm = None if offset_sigma is None else sigma_to_ppm(atom, offset_sigma)
        potenci_loop.add_data([atom, _fmt(offset_sigma), _fmt(offset_ppm)])
    aux.add_loop(potenci_loop)

    # The one loop a reader needs: total ppm to subtract from a deposited shift.
    total_loop = _offset_loop("Total_offsets", ["Atom_ID", "Offset_ppm"])
    for atom in BACKBONE_ATOMS:
        lacs = lacs_offsets_ppm.get(atom)
        sigma = potenci_residual_offsets_sigma.get(atom)
        # A missing term makes the TOTAL unknown, not smaller: an atom whose
        # POTENCI offset was rejected has no total to publish.
        total_ppm = (
            None
            if lacs is None or sigma is None
            else total_offset_ppm(atom, lacs, sigma)
        )
        total_loop.add_data([atom, _fmt(total_ppm)])
    aux.add_loop(total_loop)
    return aux
