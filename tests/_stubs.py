"""Shared test stand-ins.

* The smallest BMRB entry ``trizod.trizod.fill_row_data`` reads: one entity, one
  assembly, one condition list and one shift table, with the samples given.
* The synthetic ``trizod dataset build`` harness of the withdrawn-entry and
  placeholder gates: scored records, a pickled entry stub and a run of the real
  ``build.main`` on a temporary root.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pynmrstar

from trizod import paths
from trizod.bmrb import bmrb
from trizod.offsets import OFFSET_COLUMNS, off_sigma_col, total_off_ppm_col
from trizod.provenance import bmrb_parser_version
from trizod.trizod import fill_row_data, output_dataset

TIERS = ("unfiltered", "tolerant", "moderate", "strict")
ATOMS = ("C", "CA", "CB", "H", "HA", "HB", "N")

# --------------------------------------------------------------------------- #
# fill_row_data
# --------------------------------------------------------------------------- #


class Conditions:
    """A condition list: pH 7, 298 K, 0.1 M, no pressure recorded."""

    def get_ionic_strength(self, **kwargs):
        return 0.1

    def get_pH(self, **kwargs):
        return 7.0

    def get_temperature(self, **kwargs):
        return 298.0

    def is_temperature_placeholder(self):
        return False

    def get_pressure_bar(self):
        return np.nan


def sample_conditions(*rows):
    """A real ``bmrb.SampleConditions``, parsed from (Type, Val, Val_units) rows.

    An empty string is written as the NMR-STAR null ``.``.
    """
    sf = pynmrstar.Saveframe.from_scratch(
        "sample_conditions_1", "_Sample_condition_list"
    )
    sf.add_tag("Sf_category", "sample_conditions")
    sf.add_tag("ID", "1")
    if rows:
        loop = pynmrstar.Loop.from_scratch("_Sample_condition_variable")
        loop.add_tag(["Type", "Val", "Val_err", "Val_units"])
        loop.add_data([[t, v or ".", ".", u or "."] for t, v, u in rows])
        sf.add_loop(loop)
    return bmrb.SampleConditions(sf)


class Sample:
    """Stand-in for ``bmrb.Sample``.

    A component is ``(ID, Assembly_ID, Entity_ID, Mol_common_name, conc, units)``.
    """

    def __init__(
        self,
        components=(),
        solvent_system=None,
        details=None,
        name=None,
        sample_type="solution",
        sample_id=None,
    ):
        self.id = sample_id
        self.name = name
        self.details = details
        self.solvent_system = solvent_system
        self.framecode = "sample_1"
        self.type = sample_type
        self.components = list(components)


class Named:
    """Stand-in for an entity or an assembly (``_Entity.Type`` polymer)."""

    def __init__(self, name=None, entity_type="polymer", entities=None):
        self.name = name
        self.type = entity_type
        self.details = None
        self.seq = None
        self.paramagnetic = None
        self.entities = [("1", "1", "$e", None)] if entities is None else entities


class ExperimentList:
    experiments = [("1", "2D 1H-15N HSQC", None, "1", None, "isotropic")]


class Entry:
    """Stand-in for ``bmrb.BmrbEntry``.

    ``samples`` maps sample IDs to ``Sample``s. By default the entry has one
    shift table, ``("1", "1", "1")``, recorded under condition list ``"1"`` and
    referencing the samples in ``referenced``; ``conditions`` and
    ``peptide_shifts`` replace those, ``assembly_entities`` the rows of the
    assembly.
    """

    def __init__(
        self,
        samples,
        referenced=("1",),
        *,
        title=None,
        details=None,
        citation_title=None,
        citation_keywords=(),
        struct_keywords=(),
        assembly_entities=None,
        conditions=None,
        peptide_shifts=None,
    ):
        self.id = "1"
        self.title = title
        self.details = details
        self.citation_title = citation_title
        self.citation_DOI = None
        self.exp_method = "NMR"
        self.exp_method_subtype = "solution"
        self.citation_keywords = citation_keywords
        self.struct_keywords = struct_keywords
        self.entities = {"1": Named(name="entity")}
        self.assemblies = {"1": Named(name="assembly", entities=assembly_entities)}
        self.samples = samples
        self.conditions = {"1": Conditions()} if conditions is None else conditions
        self.experiment_list = ExperimentList()
        self._peptide_shifts = (
            {("1", "1", "1"): (None, "1", "1", list(referenced))}
            if peptide_shifts is None
            else peptide_shifts
        )

    def get_peptide_shifts(self):
        return self._peptide_shifts


def fill(
    entry,
    perturbing_cosolvents=(),
    keywords=(),
    st_id="1",
    entity_assem_id="1",
    **kwargs,
):
    """``fill_row_data`` for shift table ``st_id`` of ``entry`` (entity 1)."""
    row = pd.Series(
        {
            "entryID": "1",
            "stID": st_id,
            "entity_assemID": entity_assem_id,
            "entityID": "1",
        }
    )
    bmrb_entries = pd.DataFrame({"entry": [entry]}, index=["1"])
    return fill_row_data(
        row,
        perturbing_cosolvents=list(perturbing_cosolvents),
        keywords=list(keywords),
        bmrb_entries=bmrb_entries,
        **kwargs,
    )


def fill_real(entry_id, st_id=None, perturbing_cosolvents=(), keywords=(), **kwargs):
    """``fill_row_data`` for a deposited entry under ``paths.RAW_BMRB``: shift
    table ``st_id``'s first chain (the entry's first chain when ``st_id`` is
    None)."""
    entry = bmrb.BmrbEntry(entry_id, paths.RAW_BMRB / f"bmr{entry_id}")
    shift_tables = entry.get_peptide_shifts()
    if st_id is None:
        key = next(iter(shift_tables))
    else:
        key = next(k for k in shift_tables if k[0] == st_id)
    row = pd.Series(
        {
            "entryID": entry_id,
            "stID": key[0],
            "entity_assemID": key[1],
            "entityID": key[2],
        }
    )
    bmrb_entries = pd.DataFrame({"entry": [entry]}, index=[entry_id])
    return fill_row_data(
        row,
        perturbing_cosolvents=list(perturbing_cosolvents),
        keywords=list(keywords),
        bmrb_entries=bmrb_entries,
        **kwargs,
    )


# --------------------------------------------------------------------------- #
# prefilter_dataframe on a hand-built frame, with a shipped tier's defaults
# --------------------------------------------------------------------------- #

#: One row that passes every shipped tier: 40 residues, every backbone shift
#: type, deposited ambient conditions, no pressure recorded, no mimetic.
PASSING_ROW = {
    "exp_method": "NMR",
    "exp_method_subtype": "solution",
    "sample_state_evidence": "solution",
    "temperature": 298.0,
    "ionic_strength": 0.1,
    "pH": 7.0,
    "seq": "A" * 40,
    "total_bbshifts": 200,
    "bbshift_types": 7,
    "bbshift_positions": 40,
    "pressure_bar": np.nan,
    "paramagnetic": False,
    "membrane_mimetic_sample": False,
}


def condition_frame(**columns):
    """``PASSING_ROW`` repeated once per value of the (list-valued) overrides."""
    n = max((len(v) for v in columns.values()), default=1)
    data = {key: [value] * n for key, value in PASSING_ROW.items()}
    data.update({key: list(values) for key, values in columns.items()})
    return pd.DataFrame(data)


def tier_kwargs(tier):
    """The ``prefilter_dataframe`` arguments of shipped tier ``tier``, from
    ``filter_defaults``, with no keyword or cosolvent list (a hand-built frame
    has none of their columns). The physical-state list applies only to a frame
    with a ``physical_state`` column."""
    from trizod.trizod import filter_defaults

    d = filter_defaults.loc[tier]
    return {
        "method_whitelist": list(d["exp-method-whitelist"]),
        "method_blacklist": list(d["exp-method-blacklist"]),
        "temperature_range": list(d["temperature-range"]),
        "ionic_strength_range": list(d["ionic-strength-range"]),
        "pH_range": list(d["pH-range"]),
        "peptide_length_range": [*d["peptide-length-range"], np.inf][:2],
        "min_backbone_shift_types": d["min-backbone-shift-types"],
        "min_backbone_shift_positions": d["min-backbone-shift-positions"],
        "min_backbone_shift_fraction": d["min-backbone-shift-fraction"],
        "max_noncanonical_fraction": d["max-noncanonical-fraction"],
        "max_x_fraction": d["max-x-fraction"],
        "keywords": [],
        "perturbing_cosolvents": [],
        "exclude_paramagnetic": d["exclude-paramagnetic"],
        "physical_state_blacklist": list(d["physical-state-blacklist"]),
        "method_fallback": d["method-fallback"],
        "max_pressure_bar": d["max-pressure-bar"],
        "exclude_membrane_mimetic": d["exclude-membrane-mimetic"],
    }


def prefilter_tier(df, tier, item=0, **overrides):
    """``prefilter_dataframe`` with :func:`tier_kwargs` of ``tier``, replaced
    by ``overrides``.

    Returns element ``item`` of its result tuple (0: the frame with
    ``pass_pre``, 2: ``sels_pre``), or the whole tuple when ``item`` is None.
    """
    from trizod.pipeline import prefilter_dataframe

    out = prefilter_dataframe(df, **{**tier_kwargs(tier), **overrides})
    return out if item is None else out[item]


# --------------------------------------------------------------------------- #
# scored frames: postfilter_dataframe and output_dataset
# --------------------------------------------------------------------------- #

#: One chain with every column ``output_dataset`` reads. Deliberately
#: hand-written rather than derived from the Parquet builder: if
#: ``output_dataset`` starts reading a column this row lacks, the selection
#: raises and the tests say so, which is the same failure the builder would
#: otherwise absorb in silence.
SCORED_ROW = {
    "stID": "1",
    "entity_assemID": "1",
    "entityID": "1",
    "entity_name": "test peptide",
    "exp_method": "NMR",
    "exp_method_subtype": "solution",
    "sample_state_evidence": "solution",
    "physical_state": "native",
    "cosolvent_evidence": False,
    "membrane_mimetic": "SDS;micelle",
    "membrane_mimetic_sample": True,
    "citation_DOI": "10.1000/xyz",
    "citation_title": "A title",
    "ionic_strength": 0.15,
    "ionic_strength_imputed": False,
    "pH": 7.0,
    "pH_imputed": False,
    "temperature": 298.0,
    "temperature_imputed": False,
    "temperature_placeholder": False,
    "pressure_bar": 1.01325,
    "bbshift_atoms": ["CA", "N"],
    "lacs_fitted_atoms": [],
    "bbshift_positions_post": 5,
    "bbshift_types_post": 3,
    "total_bbshifts": 15,
    "seq": "AGAGA",
    "k": [3] * 5,
    "zscores": [0.5] * 5,
    "gscores": [0.25] * 5,
    "pass_post": True,
    **dict.fromkeys(OFFSET_COLUMNS, 0.0),
}


def scored_frame(**columns):
    """``SCORED_ROW`` repeated once per value of the (list-valued) overrides,
    as entries 12345, 12346, ..."""
    n = max((len(v) for v in columns.values()), default=1)
    data = {"entryID": [str(12345 + i) for i in range(n)]}
    data.update({key: [value] * n for key, value in SCORED_ROW.items()})
    data.update({key: list(values) for key, values in columns.items()})
    return pd.DataFrame(data)


def emit_scores_json(frame, tmp_path, score_types=("zscores",)):
    """The records ``output_dataset`` writes for ``frame``."""
    output_dataset(
        frame,
        tmp_path / "scores",
        "json",
        list(score_types),
        4,
        include_shifts=False,
        no_shift_averaging=False,
    )
    with (tmp_path / "scores.json").open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def post_frame(n):
    """``n`` rows that pass every post-filter criterion."""
    data = {
        "seq": ["A" * 20] * n,
        "zscores": [np.zeros(20)] * n,
        "bbshift_types_post": [4] * n,
        "bbshift_positions_post": [18] * n,
        "pass_pre": [True] * n,
    }
    for atom in ATOMS:
        data[off_sigma_col(atom)] = [0.0] * n
    return pd.DataFrame(data)


# --------------------------------------------------------------------------- #
# synthetic `trizod dataset build`
# --------------------------------------------------------------------------- #


def scored_record(rid: str, seq: str, n_bb_pos: int) -> dict:
    """A ``scores.json`` record for chain ``rid`` with every field build reads."""
    entry_id, st_id, assem_id, entity_id = rid.split("_")
    rec = {
        "ID": rid,
        "entryID": entry_id,
        "stID": st_id,
        "entity_assemID": assem_id,
        "entityID": entity_id,
        "seq": seq,
        "bbshift_positions_post": n_bb_pos,
        "bbshift_types_post": 5,
        "total_bbshifts": n_bb_pos * 5,
        "entity_name": "stub",
        "ionic_strength": 0.1,
        "pH": 7.0,
        "temperature": 298.0,
    }
    for atom in ATOMS:
        rec[off_sigma_col(atom)] = 0.1
        rec[total_off_ppm_col(atom)] = 0.05
    return rec


def stub_entry(bound: bool = False, assembly_rows=()):
    """Smallest object ``composition.detect_bound`` classifies; unbound unless
    ``bound`` adds a nucleic-acid entity, which makes it a bound complex. With
    ``assembly_rows`` the entry has an assembly of those."""
    entities = {
        "1": SimpleNamespace(
            id="1",
            name="stub",
            type="polymer",
            polymer_type="polypeptide(L)",
            nonpolymer_comp_id="",
            nonpolymer_comp_label="",
        )
    }
    if bound:
        entities["2"] = SimpleNamespace(
            id="2",
            name="dna",
            type="polymer",
            polymer_type="polydeoxyribonucleotide",
            nonpolymer_comp_id="",
            nonpolymer_comp_label="",
        )
    assemblies = {}
    if assembly_rows:
        assemblies["1"] = SimpleNamespace(
            id="1",
            entities=[("1", "1", "$stub", "native")],
            entity_assembly_rows=list(assembly_rows),
        )
    return SimpleNamespace(
        entities=entities,
        assemblies=assemblies,
        chem_comps={},
        parser_version=bmrb_parser_version(),
    )


def run_build(
    tmp_path: Path,
    by_tier: dict[str, list[dict]],
    *extra: str,
    bound_entries: frozenset[str] = frozenset(),
) -> Path:
    """Write a synthetic root, run ``build.main`` on it, return final_dataset/."""
    from trizod.dataset import build

    root = tmp_path / "root"
    pkl_dir = root / "tmp" / "bmrb_entries"
    pkl_dir.mkdir(parents=True)
    entry_ids = set()
    for tier in TIERS:
        tier_dir = root / "data" / "interim" / "scored" / tier
        tier_dir.mkdir(parents=True)
        with (tier_dir / "scores.json").open("w") as fh:
            for rec in by_tier.get(tier, []):
                fh.write(json.dumps(rec) + "\n")
                entry_ids.add(rec["entryID"])
    for eid in entry_ids:
        with (pkl_dir / f"{eid}.pkl").open("wb") as fh:
            pickle.dump(stub_entry(bound=eid in bound_entries), fh)
    work = tmp_path / "work"
    build.main(["--work-dir", str(work), "--root", str(root), *extra])
    return work / "final_dataset"
