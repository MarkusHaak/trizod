"""NMR-STAR v3 parsing of one BMRB entry, and the shift tables read from it.

:class:`BmrbEntry` reads a ``bmr<ID>_3.str`` file with pynmrstar into plain
Python objects, one class per saveframe category the pipeline needs: the
assemblies (:class:`Assembly`), entities (:class:`Entity`), non-polymer
components (:class:`ChemComp`), samples (:class:`Sample`), sample conditions
(:class:`SampleConditions`), the experiment list (:class:`ExperimentList`) and
the assigned chemical shift lists (:class:`ShiftTable`).
:meth:`BmrbEntry.get_peptide_shifts` links the shifts of each L-polypeptide
chain to its conditions, assembly and samples.

A loop is read by zipping the tag columns read from it, so a loop that lacks
one of those tags reads as no rows (``Assembly.entity_assembly_rows`` pads
instead).

Deposited values are kept as deposited strings; the getters of
:class:`SampleConditions` convert them to pH, K, M and bar, with the repairs
and defaults their docstrings state. :func:`get_valid_bbshifts` builds the
backbone shift arrays the scorer reads, and :func:`get_deposited_shifts` the
long shift table of the release.

This file is hashed into ``provenance.bmrb_parser_version()``, the key of the
``tmp/bmrb_entries/`` pickle cache, and into the score stamp: any edit, a
comment included, re-parses every cached entry. The attribute names of the
parsed classes are public: the pipeline, the dataset build and the scripts
read them, and the pickles store them.
"""

import logging
import re
from collections import namedtuple
from pathlib import Path

import numpy as np
import pandas as pd
import pynmrstar

from trizod.constants import AA3TO1, BACKBONE_ATOMS
from trizod.provenance import bmrb_parser_version, file_sha256

#: The logger of every parse message. Named ``trizod.bmrb``, not ``__name__``:
#: the CLI and the scripts silence it by that name.
log = logging.getLogger("trizod.bmrb")

# One ``_Entity_assembly`` record, with the tags that describe *how* an entity
# appears in an assembly. ``Assembly.entities`` keeps its historical 4-tuple
# shape for backward compatibility; this carries the full row.
EntityAssemblyRow = namedtuple(
    "EntityAssemblyRow",
    [
        "id",
        "name",
        "entity_id",
        "entity_label",
        "physical_state",
        "conformational_isomer",
        "magnetic_equivalence_group",
        "details",
    ],
)


def get_tag_vals(
    sf, tag, warn=None, default=None, strip_str=False, indices=None, empty_val_str="."
):
    """The values of ``tag`` in the saveframe ``sf``, as deposited strings.

    Parameters
    ----------
    sf : pynmrstar.Saveframe
        The saveframe to read.
    tag : str
        Full tag name, a saveframe tag (``"_Entity.ID"``) or a loop tag
        (``"_Atom_chem_shift.Val"``).
    warn : str, optional
        Logged as a warning when the tag cannot be read.
    default
        Returned when the tag cannot be read.
    strip_str : bool
        Strip surrounding whitespace from every value.
    indices : int or list of int, optional
        Return only the value at this index (a scalar), or at these indices.
    empty_val_str : str
        The NMR-STAR null value, returned as ``""``; a falsy value keeps it.

    Returns
    -------
    list of str, str or ``default``
        Every value of the tag (one per loop row), or the ``indices``
        selection. ``default`` when the tag is absent or ``indices`` lies
        outside the values: any exception is read as "not deposited".
    """
    try:
        vals = sf.get_tag(tag)
        if strip_str:
            vals = [v.strip() for v in vals]
        if empty_val_str:
            vals = [v if v != empty_val_str else "" for v in vals]
        if indices is not None:
            if isinstance(indices, list):
                vals = [vals[i] for i in indices]
            else:
                vals = vals[indices]
        return vals
    except Exception:
        if warn:
            log.warning(warn)
        log.debug("failed to retrieve tag %s", tag)
    return default


#: A character of a deposited one-letter sequence that is not a letter.
_NON_LETTER = re.compile(r"[^A-Z]")
#: A run of non-letters ending the sequence.
_TRAILING_NON_LETTERS = re.compile(r"[^A-Z]+$")


def normalize_sequence(deposited: str) -> str | None:
    """The parsed form of ``_Entity.Polymer_seq_one_letter_code`` (release
    audit D15).

    Whitespace (the line breaks of the NMR-STAR text field) is dropped and
    letters are upper-cased. A TRAILING run of non-letters -- the
    translation-stop symbol ``*`` (bmr50015), a typed apostrophe (bmr52376) --
    is no residue and is stripped; this happens here, before any per-residue
    array is built, so the sequence and every array lose the position together
    (no shift of either entry references it). An INTERNAL non-letter (a ``-`` in
    bmr53341, an entry without shifts) becomes ``X``, one for one, so the
    residue numbering of the shifts still holds. The released chains hold the
    20 standard residues plus X, U and Z only. None when nothing is left.
    """
    seq = "".join(deposited.split()).upper()
    seq = _NON_LETTER.sub("X", _TRAILING_NON_LETTERS.sub("", seq))
    return seq or None


def comp_index_sequence(ids, comp_ids) -> str | None:
    """The sequence an ``_Entity_comp_index`` loop names: one letter per
    component, X for a non-standard one (a modified residue, a cap). None when
    the loop is absent or its IDs are not 1..n, so that position i cannot be
    read as ``Comp_index_ID`` i."""
    ids = [str(i).strip() for i in ids or []]
    if not comp_ids or ids != [str(i) for i in range(1, len(comp_ids) + 1)]:
        return None
    return "".join(AA3TO1.get(str(c).strip().upper(), "X") for c in comp_ids)


def agrees_with_comp_index(seq: str, comp_seq: str) -> bool:
    """Does the one-letter code ``seq`` name the residues of the comp index?

    Every standard residue of the comp index must have its letter at its
    position; a non-standard one may be X or a parent letter (25082 writes Y
    for PTR). The comp index may be longer only by non-standard components at
    the end: a C-terminal cap, or bmr50015's stop symbol, which the code does
    not list as a residue.
    """
    if len(seq) > len(comp_seq):
        return False
    head = all(c in ("X", s) for s, c in zip(seq, comp_seq))
    return head and set(comp_seq[len(seq) :]) <= {"X"}


def entity_sequence(one_letter: str | None, comp_seq: str | None) -> str | None:
    """The sequence of a polypeptide entity (source-check N3).

    The shifts point into the comp index (``Comp_index_ID``, NMR-STAR
    dictionary), not into ``_Entity.Polymer_seq_one_letter_code``. The code is
    kept where it agrees with the comp index (``agrees_with_comp_index``); where
    it does not, or is absent, the comp index is the sequence. In the
    2026-11-11 snapshot that is 28 polypeptide entities, and every shift of
    each matches the comp index: bmr50010's code carries a His at 248 that its
    249 components lack, bmr52460 lists no N-terminal ACE, and bmr6524, 6526
    and 18689 deposit no code.
    """
    if comp_seq is None or (
        one_letter is not None and agrees_with_comp_index(one_letter, comp_seq)
    ):
        return one_letter
    return comp_seq


class Entity:
    """An ``entity`` saveframe: one distinct molecule of the entry.

    ``seq`` is the one-letter sequence of a polymer (:func:`normalize_sequence`).
    For a polypeptide, the comp index replaces a code that is absent or
    disagrees with it (:func:`entity_sequence`); None when there is neither. The other
    attributes are the deposited tag values (``""`` for the NMR-STAR null,
    None when the tag is absent).
    """

    def __init__(self, sf):
        super().__init__()
        self.id = get_tag_vals(sf, "_Entity.ID", indices=0)
        self.name = get_tag_vals(sf, "_Entity.Name", indices=0)
        self.details = get_tag_vals(sf, "_Entity.Details", indices=0)
        self.type = get_tag_vals(sf, "_Entity.Type", indices=0)
        self.polymer_type = get_tag_vals(sf, "_Entity.Polymer_type", indices=0)
        self.polymer_type_details = get_tag_vals(
            sf, "_Entity.Polymer_type_details", indices=0
        )
        # Ligand identity. _Entity.Type is never "metal" (the dictionary allows
        # polymer, non-polymer, water, aggregate and solvent; the 2026-11-11
        # snapshot holds polymer, non-polymer, water and (D-)SACCHARIDE), so the
        # PDB chem-comp code is the only handle on what a non-polymer entity is.
        self.nonpolymer_comp_id = get_tag_vals(
            sf, "_Entity.Nonpolymer_comp_ID", indices=0
        )
        self.nonpolymer_comp_label = get_tag_vals(
            sf, "_Entity.Nonpolymer_comp_label", indices=0
        )
        self.seq = get_tag_vals(sf, "_Entity.Polymer_seq_one_letter_code", indices=0)
        if self.seq is not None and self.seq not in ["", "."]:
            self.seq = normalize_sequence(self.seq)
        else:
            self.seq = None
        if self.type == "polymer" and str(self.polymer_type).startswith("polypeptide"):
            comp_seq = comp_index_sequence(
                get_tag_vals(sf, "_Entity_comp_index.ID", default=[]),
                get_tag_vals(sf, "_Entity_comp_index.Comp_ID", default=[]),
            )
            seq = entity_sequence(self.seq, comp_seq)
            if seq != self.seq:
                log.info(
                    "entity %s: one-letter code disagrees with the comp index, "
                    "using the comp index",
                    self.id,
                )
            self.seq = seq
        self.paramagnetic = get_tag_vals(sf, "_Entity.Paramagnetic", indices=0)

    def __str__(self):
        if self.seq is not None:
            long_seq = isinstance(self.seq, str) and len(self.seq) > 13
            shown = self.seq[:10] + "..." if long_seq else self.seq
            seq_str = f', seq="{shown}"'
        else:
            seq_str = ""
        return f'(Entity {self.id}: name="{self.name}", type="{self.type}"{seq_str})'

    def __repr__(self):
        return f"<Entity {self.id}>"


class Assembly:
    """An ``assembly`` saveframe: the molecular system and the entities in it.

    ``entities`` holds one ``(ID, Entity_ID, Entity_label, Physical_state)``
    tuple per ``_Entity_assembly`` row, the entity assembly ID first;
    ``entity_assembly_rows`` the full rows, as :data:`EntityAssemblyRow`.
    """

    def __init__(self, sf):
        super().__init__()
        self.name = get_tag_vals(sf, "_Assembly.Name", indices=0)
        self.id = get_tag_vals(sf, "_Assembly.ID", indices=0)
        self.details = get_tag_vals(sf, "_Assembly.Details", indices=0)
        self.n_components = get_tag_vals(
            sf, "_Assembly.Number_of_components", indices=0
        )
        self.organic_ligands = get_tag_vals(sf, "_Assembly.Organic_ligands", indices=0)
        self.metal_ions = get_tag_vals(sf, "_Assembly.Metal_ions", indices=0)
        self.paramagnetic = get_tag_vals(sf, "_Assembly.Paramagnetic", indices=0)
        self.molecules_in_chemical_exchange = get_tag_vals(
            sf, "_Assembly.Molecules_in_chemical_exchange", indices=0
        )
        self.entities = list(
            zip(
                get_tag_vals(sf, "_Entity_assembly.ID", default=[]),
                get_tag_vals(sf, "_Entity_assembly.Entity_ID", default=[]),
                get_tag_vals(sf, "_Entity_assembly.Entity_label", default=[]),
                get_tag_vals(sf, "_Entity_assembly.Physical_state", default=[]),
            )
        )
        # Full _Entity_assembly records. Kept separate from ``entities`` so the
        # historical 4-tuple contract stays intact, and padded rather than
        # zipped so one absent tag cannot collapse the whole list to empty.
        ids = get_tag_vals(sf, "_Entity_assembly.ID", default=[]) or []

        def _col(tag):
            vals = get_tag_vals(sf, f"_Entity_assembly.{tag}", default=[]) or []
            return list(vals) + [""] * (len(ids) - len(vals))

        self.entity_assembly_rows = [
            EntityAssemblyRow(*row)
            for row in zip(
                ids,
                _col("Entity_assembly_name"),
                _col("Entity_ID"),
                _col("Entity_label"),
                _col("Physical_state"),
                _col("Conformational_isomer"),
                _col("Magnetic_equivalence_group_code"),
                _col("Details"),
            )
        ]

    def __str__(self):
        return f"(Assembly {self.id}: entities {[(e[0], e[1]) for e in self.entities]}, {self.n_components} components)"

    def __repr__(self):
        return f"<Assembly {self.id}>"


class ChemComp:
    """A ``chem_comp`` saveframe — the definition of a non-polymer component.

    ``Formula`` is the load-bearing tag: it is what tells a ``ZN`` entity apart
    from a ``GDP`` one without maintaining a hand-written code list.
    """

    def __init__(self, sf):
        super().__init__()
        self.id = get_tag_vals(sf, "_Chem_comp.ID", indices=0)
        self.name = get_tag_vals(sf, "_Chem_comp.Name", indices=0)
        self.type = get_tag_vals(sf, "_Chem_comp.Type", indices=0)
        self.formula = get_tag_vals(sf, "_Chem_comp.Formula", indices=0)

    def __str__(self):
        return f'(ChemComp {self.id}: formula="{self.formula}", name="{self.name}")'

    def __repr__(self):
        return f"<ChemComp {self.id}>"


#: bar per deposited pressure unit. Keys are the deposited
#: ``_Sample_condition_variable.Val_units`` lower-cased with whitespace removed,
#: so ``mm Hg`` is ``mmhg`` and ``ATM`` is ``atm``. Every unit deposited in the
#: corpus is here except the meaningless ones ('.', '1'), which stay unknown.
PRESSURE_UNITS_TO_BAR = {
    "bar": 1.0,
    "mbar": 1e-3,
    "kbar": 1e3,
    "pa": 1e-5,
    "hpa": 1e-3,
    "kpa": 1e-2,
    "mpa": 10.0,
    "atm": 1.01325,
    "mmhg": 133.322387415e-5,
    "torr": 1.01325 / 760.0,
    "psi": 6894.757293168e-5,
}

#: Deposited non-numeric pressure values that do mean one standard atmosphere
#: (50 condition lists deposit 'ambient', unit atm). A recorded value, not a gap.
AMBIENT_PRESSURE_VALUES = frozenset({"ambient", "atmospheric"})

#: A pressure deposited in the unit "bar" with a value in this range (inclusive)
#: is read as hPa. The corpus's pressures are bimodal -- about 1 bar, or
#: 2,000-2,500 bar -- and nothing is measured near 1 kbar, so "1013 bar"
#: (bmr25704, the only case in the 2026-11-11 snapshot) is one atmosphere
#: written in hPa/mbar, not a high-pressure sample.
HPA_AS_BAR_RANGE = (900.0, 1100.0)

#: Sample pressure (bar) at and above which a chain counts as high pressure:
#: the ``max-pressure-bar`` default of the tolerant, moderate and strict tiers
#: (``trizod.trizod.filter_defaults``) and the release's ``high_pressure`` flag.
#: 400 bar already shifts random-coil N/HN by ~0.24-0.30 sigma (Koehler et al.
#: 2012), and kilobar pressure populates partially unfolded states (Akasaka
#: 2003); any cut between ~10 and 500 bar selects the same deposits.
HIGH_PRESSURE_BAR = 400.0

#: Raw deposited temperature values that are a placeholder, not a measurement:
#: exactly "273" or "273.0" with the unit K or none (never 273.15 or 273.65).
#: Exactly 273 K appears in 12.9 % of the ADIT-NMR entries submitted from July
#: 2010 to mid-2020 against 0.6 % of all others, and for 237 of 247 checkable
#: such entries the co-deposited PDB entry reports another temperature (mostly
#: 298 K). ``SampleConditions.get_temperature`` reads it as not deposited unless
#: the entry's own text states 0 C (``states_zero_celsius``).
TEMPERATURE_PLACEHOLDER_VALUES = frozenset({"273", "273.0"})
TEMPERATURE_PLACEHOLDER_UNITS = frozenset({"k", ""})

#: Text that states a sample temperature of 0 C: "273 K", "273K", "273 Kelvin",
#: or "0 °C", "0.0 oC", "0 degC", "0 ºC" (case-insensitive). A digit or point
#: before the number is excluded, so "1273 K", "0.273 K" and "25.0 °C" do not
#: count, and so is a letter after the unit, so "273 kDa" does not either.
_ZERO_CELSIUS_RE = re.compile(
    r"(?<![\d.])273\s?K(?:elvin)?(?![a-z])"
    r"|(?<![\d.])0(?:\.0+)?\s?(?:°|º|o|deg)\s?C(?:elsius)?(?![a-z])",
    re.IGNORECASE,
)


def states_zero_celsius(text) -> bool:
    """Does ``text`` state a temperature of 0 C (273 K)?"""
    return bool(text) and _ZERO_CELSIUS_RE.search(str(text)) is not None


#: pH-like ``_Sample_condition_variable.Type`` values, keyed lower-case without
#: whitespace, mapped to the scale they report. The NMR-STAR dictionary allows
#: all three: ``pH``, ``pH*`` (a glass-electrode reading in D2O, uncorrected)
#: and ``pD``. The archive holds 255 pH* and 89 pD rows, and a row typed pH may
#: name its scale in Val_units instead (72 rows say ``pD``, 91 say ``pH*``).
PH_SCALES = {"ph": "pH", "ph*": "pH*", "pd": "pD"}

#: Which pH-like row a condition list is read from when it holds several
#: (bmr4052 deposits both 'pH 5.1' and 'pH* 5.5'): a plain pH row first, then a
#: pH* reading, then a pD -- among the rows whose value holds a number, so an
#: unparseable 'pH n/a' never hides a recorded pH*. Within one rank the last
#: row wins, as it always did.
PH_SCALE_RANK = {"pH": 0, "pH*": 1, "pD": 2}

#: pD -> pH* offset. A glass electrode calibrated in H2O buffers reads about 0.4
#: units *below* the pD of a D2O sample (pD = meter reading + 0.4; Glasoe & Long
#: 1960, Rubinson 2017 Anal. Methods SI), so a deposited pD is brought onto the
#: meter-reading scale as pD - 0.4. A pH* (meter) reading is then used as pH
#: unchanged, the usual NMR convention: the electrode isotope effect and the
#: D2O shift of the side-chain pKa values roughly cancel.
PD_TO_PH_STAR_OFFSET = 0.4

#: Physically possible values. A value recorded outside them (bmr18863 deposits
#: pH 0.000; 59 condition lists deposit temperatures of 110-248 K or 380-398 K)
#: is INVALID, not missing: the getters return NaN for it at every tier, never
#: the default, so the tier windows keep rejecting the entry and unfiltered does
#: not score it under invented conditions. Defaults stay reserved for values
#: that are absent (or not a number at all). Temperature is checked in K, after
#: unit conversion; pH after the pD conversion.
PH_RANGE = (0.5, 14.0)
TEMPERATURE_RANGE_K = (250.0, 373.0)

#: Ionic-strength units (``_key`` form) that name no unit: the deposition
#: form's 'Not defined', or nothing. A ZERO deposited with one of them is the
#: form's placeholder, not a salt-free sample (104 condition lists of the
#: 2026-11-11 snapshot deposit '0 Not defined'), and is read as not deposited.
#: Any other value is read as molar, as before.
IONIC_STRENGTH_NO_UNIT = frozenset({"notdefined", "", ".", "n/a", "na"})

#: Ionic-strength units that are the ionic-strength symbol mu itself, i.e. a
#: value already in M -- not "micro" (bmr4065: '0.150 mu' is 0.15 M). Greek
#: small mu and the micro sign are both accepted.
IONIC_STRENGTH_MU_UNITS = frozenset({"mu", "\u03bc", "\u00b5"})

_NUMBER = r"(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][-+]?\d+)?"
_UNIT_IN_VALUE = "[A-Za-z\u00b0\u00b5\u03bc%]+"  # letters, degree, micro, mu, %
_SINGLE_VALUE_RE = re.compile(rf"^([-+]?{_NUMBER})\s*({_UNIT_IN_VALUE})?$")
_RANGE_VALUE_RE = re.compile(
    rf"^({_NUMBER})\s*(?:-|\u2013|\u2014|to)\s*({_NUMBER})\s*({_UNIT_IN_VALUE})?$"
)


def _number(text):
    """float() that also reads a decimal comma ('293,15', '0,092')."""
    if "," in text:
        whole, _, frac = text.partition(",")
        # '1,000' is a thousands separator as often as a decimal comma, so a
        # comma before exactly three digits is ambiguous -- unless the integer
        # part is 0 ('0,092' M), which no thousands separator follows.
        if len(re.match(r"\d*", frac).group()) == 3 and whole.lstrip("+-") not in (
            "",
            "0",
        ):
            return np.nan
        text = text.replace(",", ".")
    return float(text)


def parse_condition_value(val):
    """``(number, unit)`` read from a deposited ``_Sample_condition_variable.Val``.

    Anything ``float()`` accepts is returned as before, with no unit. Otherwise
    the deposited free text is read leniently: a unit written into the value
    ('281.5K', '298 K') is split off and returned, a decimal comma is read as a
    decimal point, and a range ('298-303', '230 to 283', '7.5-8') is read as its
    **midpoint** -- the best single value for a condition the depositor only
    bracketed. Bounds ('<0.1'), words and anything else are ``(nan, "")``.
    """
    if val is None:
        return np.nan, ""
    try:
        return float(val), ""
    except (TypeError, ValueError):
        pass
    text = str(val).strip()
    match = _SINGLE_VALUE_RE.match(text)
    if match:
        return _number(match.group(1)), match.group(2) or ""
    match = _RANGE_VALUE_RE.match(text)
    if match:
        low, high = _number(match.group(1)), _number(match.group(2))
        # a range is read as its midpoint ('298-303' K -> 300.5 K)
        return (low + high) / 2.0, match.group(3) or ""
    return np.nan, ""


def _key(text):
    """Lookup key of a deposited Type/unit: lower case, all whitespace removed,
    ``""`` for None ('mm Hg' -> 'mmhg', ' pH* ' -> 'ph*')."""
    return "".join(str(text or "").split()).lower()


def _ph_scale(type_, unit):
    """``'pH'``, ``'pH*'`` or ``'pD'`` for a pH-like condition row, else None.

    The Type decides; only a row typed plain pH is re-scaled by its unit (eight
    chains are typed 'pH' with the unit 'pD'). A pD row deposited with the unit
    'pH' (72 rows) is still a pD.
    """
    scale = PH_SCALES.get(_key(type_))
    if scale == "pH":
        scale = PH_SCALES.get(_key(unit), "pH")
    return scale


def _no_number(val):
    """1 when a deposited value holds no number, else 0: the first key when a
    condition list holds several rows for one quantity, so a row with a value
    beats one without whatever their types."""
    return int(np.isnan(parse_condition_value(val)[0]))


def _temperature_rank(type_):
    """Preference of a temperature-like Type: a plain 'temperature' row (0)
    over any other (1) over a controller/setting row (2), so that a
    'temperature controller setting' (bmr50428: 265 K) never overrides the
    calibrated sample temperature (283 K) but is still used when it is the
    only temperature deposited (bmr15380, 16484, 18809, ...)."""
    if type_ in ("temperature", "temp"):
        return 0
    if "controller" in type_ or "setting" in type_:
        return 2
    return 1


class SampleConditions:
    """A ``sample_conditions`` saveframe: the conditions of one condition list.

    ``pH``, ``temperature``, ``ionic_strength`` and ``pressure`` hold the
    deposited ``(Val, Val_units)`` of the ``_Sample_condition_variable`` row
    read for each quantity, ``(None, None)`` when there is none. Of several pH
    or temperature rows, a row whose value holds a number beats one without,
    then a plain pH beats a pH* and a pD (``PH_SCALE_RANK``) and a plain
    temperature beats a controller setting (``_temperature_rank``); among
    equals, and for ionic strength and pressure, the last row wins. The
    ``get_*`` methods convert the values (pH, K, M, bar).
    """

    def __init__(self, sf):
        super().__init__()
        self.id = get_tag_vals(sf, "_Sample_condition_list.ID", indices=0)
        # Free text searched (with the entry's) for a stated 0 C, which keeps a
        # deposited 273 K -- see TEMPERATURE_PLACEHOLDER_VALUES.
        self.name = get_tag_vals(sf, "_Sample_condition_list.Name", indices=0)
        self.framecode = get_tag_vals(
            sf, "_Sample_condition_list.Sf_framecode", indices=0
        )
        self.details = get_tag_vals(sf, "_Sample_condition_list.Details", indices=0)
        #: Does the entry's own text state 0 C? Set by ``BmrbEntry`` for every
        #: condition list of the entry, since the evidence is entry-wide.
        self.zero_celsius_stated = False
        self.ionic_strength = (None, None)
        self.pH = (None, None)
        #: scale of the row ``self.pH`` was read from ('pH', 'pH*', 'pD'), or None
        self.pH_scale = None
        self.pressure = (None, None)
        self.temperature = (None, None)
        info = list(
            zip(
                get_tag_vals(sf, "_Sample_condition_variable.Type", default=[]),
                get_tag_vals(sf, "_Sample_condition_variable.Val", default=[]),
                get_tag_vals(sf, "_Sample_condition_variable.Val_units", default=[]),
            )
        )
        ph_rank = temperature_rank = None
        for t, val, unit in info:
            # 'ionic_strength' (bmr4345) is 'ionic strength'.
            t_norm = " ".join(str(t).replace("_", " ").split()).lower()
            ph_scale = _ph_scale(t_norm, unit)
            if "ionic strength" in t_norm:
                self.ionic_strength = (val, unit)
            elif ph_scale is not None:
                rank = (_no_number(val), PH_SCALE_RANK[ph_scale])
                if ph_rank is None or rank <= ph_rank:
                    self.pH, self.pH_scale, ph_rank = (val, unit), ph_scale, rank
            elif t_norm == "pressure":
                self.pressure = (val, unit)
            elif "temp" in t_norm:
                rank = (_no_number(val), _temperature_rank(t_norm))
                if temperature_rank is None or rank <= temperature_rank:
                    self.temperature, temperature_rank = (val, unit), rank
            else:
                log.debug("Skipping sample condition %s = %s %s", t, val, unit)

    def convert_val(self, val, return_unit=False):
        """The number in a deposited value (see ``parse_condition_value``), NaN
        when there is none; with ``return_unit``, ``(number, unit-in-value)``."""
        num, unit = parse_condition_value(val)
        if np.isnan(num):
            log.debug("failed to convert value %s", val)
        return (num, unit) if return_unit else num

    def get_pH_scale(self):
        """Scale of the row ``get_pH`` reads -- 'pH', 'pH*' or 'pD' -- or None
        when the condition list records no pH-like row."""
        scale = getattr(self, "pH_scale", None)
        if scale is None and self.pH[0] is not None:
            # set directly (tests build bare instances): infer from the unit
            scale = _ph_scale("pH", self.pH[1])
        return scale

    def get_pH(self, return_default=True):
        """pH, with a pH* reading used as is and a pD converted to pD - 0.4
        (``PD_TO_PH_STAR_OFFSET``). An absent value is 7.0 with
        ``return_default``, else NaN; a recorded value outside ``PH_RANGE`` is
        invalid and NaN regardless of ``return_default``."""
        val = self.convert_val(self.pH[0])
        if self.get_pH_scale() == "pD":
            # rounded so a pD of 6.8 is stored as 6.4, not 6.3999999999999995
            val = round(val - PD_TO_PH_STAR_OFFSET, 10)
        if not np.isnan(val) and not PH_RANGE[0] <= val <= PH_RANGE[1]:
            log.info(
                "Impossible pH %s for sample condition %s, invalid (NaN)", val, self.id
            )
            return np.nan
        if np.isnan(val) and return_default:
            log.info(
                "No information on pH for sample condition %s, assuming 7.0", self.id
            )
            return 7.0
        return val

    def _missing_temperature(self, return_default):
        """298 K, the default for an absent temperature, with
        ``return_default``; else NaN."""
        if return_default:
            log.info(
                "No information on temperature for sample condition %s, assuming 298 K",
                self.id,
            )
            return 298.0
        return np.nan

    def is_temperature_placeholder(self):
        """Is the deposited temperature the 273 K placeholder, read as absent?

        True when the raw value is exactly "273" or "273.0" with the unit K or
        none (``TEMPERATURE_PLACEHOLDER_VALUES``) and the entry's own text does
        not state 0 C (``zero_celsius_stated``).
        """
        val, unit = getattr(self, "temperature", (None, None))
        if val is None or str(val).strip() not in TEMPERATURE_PLACEHOLDER_VALUES:
            return False
        if _key(unit).strip(".") not in TEMPERATURE_PLACEHOLDER_UNITS:
            return False
        return not getattr(self, "zero_celsius_stated", False)

    def get_temperature(self, return_default=True, assume_si=True, fix_outliers=True):
        """Temperature in K. A unit written into the value ('281.5K') is used
        over Val_units. An absent value is 298 K with ``return_default``, else
        NaN; a recorded value outside ``TEMPERATURE_RANGE_K`` is invalid and NaN
        regardless of ``return_default``. The 273 K placeholder
        (``is_temperature_placeholder``) is absent, not recorded.

        An unknown unit is read as K with ``assume_si``; without it the result
        is None. With ``fix_outliers``, a value not marked as °C or °F is read
        as °C in [1, 50) and as °F in [50, 100]."""
        if self.is_temperature_placeholder():
            log.info(
                "Placeholder temperature %s K for sample condition %s, "
                "read as not deposited",
                self.temperature[0],
                self.id,
            )
            return self._missing_temperature(return_default)
        val, unit_in_val = self.convert_val(self.temperature[0], return_unit=True)
        if np.isnan(val):
            return self._missing_temperature(return_default)
        unit = self.temperature[1] or ""
        unit_in_val = unit_in_val.lstrip("\u00b0").upper()  # '298k', '25\u00b0C'
        if unit_in_val in ("K", "C", "F"):
            unit = unit_in_val
        if "C" in unit:
            const0, const1, factor = 0.0, 273.15, 1.0
        elif "F" in unit:
            const0, const1, factor = -32.0, 273.15, 5.0 / 9.0
        elif unit == "K":
            const0, const1, factor = 0.0, 0.0, 1.0
        elif assume_si:
            const0, const1, factor = 0.0, 0.0, 1.0
            log.info("Temperature unit unknown: %s, assuming K", unit)
        else:
            return None
        if fix_outliers and const1 == 0.0:  # not explicitly °C or °F
            if 1 <= val < 50:
                log.info("Very low temperature: %s, assuming unit should be °C", val)
                const0, const1, factor = 0.0, 273.15, 1.0
            elif 50 <= val <= 100:
                const0, const1, factor = -32.0, 273.15, 5.0 / 9.0
                log.info("Low temperature: %s, assuming unit should be °F", val)
        kelvin = (val + const0) * factor + const1
        if not TEMPERATURE_RANGE_K[0] <= kelvin <= TEMPERATURE_RANGE_K[1]:
            log.info(
                "Impossible temperature %s K for sample condition %s, invalid (NaN)",
                kelvin,
                self.id,
            )
            return np.nan
        return kelvin

    def get_ionic_strength(
        self, return_default=True, assume_si=True, fix_outliers=True
    ):
        """Ionic strength in M. A unit written into the value ('5 mM') is used
        over Val_units: mM is divided by 1,000; M and the ionic-strength symbol
        mu (``IONIC_STRENGTH_MU_UNITS``) are molar; an unknown unit is read as
        M with ``assume_si``, else the result is NaN.

        A 0 deposited without a unit (``IONIC_STRENGTH_NO_UNIT``) is a
        placeholder, read as absent. An absent value is 0.1 M with
        ``return_default``, else None; a negative one is invalid, NaN at every
        tier. With ``fix_outliers``, a molar value above 5 is read as mM."""
        val, unit_in_val = self.convert_val(self.ionic_strength[0], return_unit=True)
        # a unit written into the value ('5 mM') is used over Val_units
        unit = self.ionic_strength[1]
        if unit_in_val in ("M", "mM") or unit_in_val.lower() in IONIC_STRENGTH_MU_UNITS:
            unit = unit_in_val
        if val == 0 and _key(unit) in IONIC_STRENGTH_NO_UNIT:
            log.info(
                "Ionic strength 0 without a unit for sample condition %s, "
                "a placeholder: read as not deposited",
                self.id,
            )
            val = np.nan
        if not np.isnan(val) and val < 0:
            # recorded but impossible: invalid (NaN) at every tier, no default
            log.info(
                "Negative ionic strength %s for sample condition %s, invalid (NaN)",
                val,
                self.id,
            )
            return np.nan
        if np.isnan(val):
            if return_default:
                log.info(
                    "No information on ionic strength for sample condition %s, "
                    "assuming 0.1 M",
                    self.id,
                )
                return 0.1
            return None
        if unit == "M":
            const1, factor = 0.0, 1.0
        elif unit == "mM":
            const1, factor = 0.0, 0.001
        elif str(unit or "").strip().lower() in IONIC_STRENGTH_MU_UNITS:
            # the symbol mu: already molar (was scaled as micromolar)
            const1, factor = 0.0, 1.0
        elif assume_si:
            const1, factor = 0.0, 1.0
            log.info("Ionic strength unit unknown: %s, assuming M", unit)
        else:
            return np.nan
        # Only the high side is repaired. Values deposited in mM below 1 mM
        # (83 chains; strict training 34167, 34826, 5845, 5849, 5880) are most
        # likely molar, but no single rule also fixes 19732, deposited as 0 M,
        # so they stay as deposited and are listed as known issues.
        if fix_outliers and factor == 1.0 and val > 5:
            log.info("High ionic strength: %s, assuming unit should be mM", val)
            factor = 0.001
        return val * factor + const1

    def get_pressure_bar(self):
        """Sample pressure in bar, or NaN when it is not recorded or not convertible.

        Converted literally from the deposited unit (``PRESSURE_UNITS_TO_BAR``).
        Unlike pH, temperature and ionic strength there is deliberately **no**
        default: an absent value, a value without a known unit, or a
        non-numeric one other than ``ambient`` is NaN (null downstream). There
        is one unit repair, ``HPA_AS_BAR_RANGE``: 900-1,100 deposited as "bar"
        is one atmosphere in hPa (bmr25704, "1013 bar"). Other implausible
        values are not re-interpreted: the 89 condition lists depositing
        ``1 Pa`` (almost certainly one atmosphere) read 1e-5 bar, as deposited.
        The tiers' ``max-pressure-bar`` filter reads this value, with NaN
        passing as ambient.
        """
        val, unit = self.pressure
        factor = PRESSURE_UNITS_TO_BAR.get(_key(unit))
        if factor is None:
            return np.nan
        text = str(val if val is not None else "").strip().lower()
        if text in AMBIENT_PRESSURE_VALUES:
            return PRESSURE_UNITS_TO_BAR["atm"]
        bar = self.convert_val(text) * factor  # NaN stays NaN
        if _key(unit) == "bar" and HPA_AS_BAR_RANGE[0] <= bar <= HPA_AS_BAR_RANGE[1]:
            log.info(
                "Pressure %s bar for sample condition %s read as hPa", val, self.id
            )
            bar *= PRESSURE_UNITS_TO_BAR["hpa"]
        return bar

    def __str__(self):
        return f"(Conditions {self.id}: pH {self.get_pH()}, {self.get_temperature()} K, {self.get_ionic_strength()} M)"

    def __repr__(self):
        return f"<Conditions {self.id}>"


class Sample:
    """A ``sample`` saveframe. ``components`` holds one ``(ID, Assembly_ID,
    Entity_ID, Mol_common_name, Concentration_val, Concentration_val_units)``
    tuple per ``_Sample_component`` row."""

    def __init__(self, sf):
        super().__init__()
        self.id = get_tag_vals(sf, "_Sample.ID", indices=0)
        self.name = get_tag_vals(sf, "_Sample.Name", indices=0)
        self.framecode = get_tag_vals(sf, "_Sample.Sf_framecode", indices=0)
        self.details = get_tag_vals(sf, "_Sample.Details", indices=0)
        # Free text such as '90% H2O/10% D2O' or 'trifluoroethanol/water' (an
        # ADIT-NMR pick-list value, deposited by 173 entries). Read by the
        # perturbing-cosolvent filter beside Details and the component names:
        # bmr34568, 34011 and 34322 name their TFE only here and in Details,
        # never as a _Sample_component.
        self.solvent_system = get_tag_vals(sf, "_Sample.Solvent_system", indices=0)
        self.type = get_tag_vals(sf, "_Sample.Type", indices=0)
        self.sub_type = get_tag_vals(sf, "_Sample.Sub_type", indices=0)
        self.components = list(
            zip(
                get_tag_vals(sf, "_Sample_component.ID", default=[]),
                get_tag_vals(sf, "_Sample_component.Assembly_ID", default=[]),
                get_tag_vals(sf, "_Sample_component.Entity_ID", default=[]),
                get_tag_vals(sf, "_Sample_component.Mol_common_name", default=[]),
                get_tag_vals(sf, "_Sample_component.Concentration_val", default=[]),
                get_tag_vals(
                    sf, "_Sample_component.Concentration_val_units", default=[]
                ),
            )
        )

    def __str__(self):
        return f"(Sample {self.id}: type {self.type}, components: {[(c[0], c[1], c[2]) for c in self.components]})"

    def __repr__(self):
        return f"<Sample {self.id}>"


class ExperimentList:
    """The ``experiment_list`` saveframe. ``experiments`` holds one ``(ID,
    Name, Raw_data_flag, Sample_ID, Sample_label, Sample_state,
    Sample_condition_list_ID, Sample_condition_list_label,
    Mass_spectrometer_ID, Mass_spectrometer_label)`` tuple per
    ``_Experiment`` row."""

    def __init__(self, sf=None):
        """``sf`` None: an entry that deposits no experiment list (an empty one)."""
        super().__init__()
        self.id = self.details = None
        self.experiments = []
        if sf is None:
            return
        self.id = get_tag_vals(sf, "_Experiment_list.ID", indices=0)
        self.details = get_tag_vals(sf, "_Experiment_list.Details", indices=0)
        self.experiments = list(
            zip(
                get_tag_vals(sf, "_Experiment.ID", default=[]),
                get_tag_vals(sf, "_Experiment.Name", default=[]),
                get_tag_vals(sf, "_Experiment.Raw_data_flag", default=[]),
                get_tag_vals(sf, "_Experiment.Sample_ID", default=[]),
                get_tag_vals(sf, "_Experiment.Sample_label", default=[]),
                get_tag_vals(sf, "_Experiment.Sample_state", default=[]),
                get_tag_vals(sf, "_Experiment.Sample_condition_list_ID", default=[]),
                get_tag_vals(sf, "_Experiment.Sample_condition_list_label", default=[]),
                get_tag_vals(sf, "_Experiment.Mass_spectrometer_ID", default=[]),
                get_tag_vals(sf, "_Experiment.Mass_spectrometer_label", default=[]),
            )
        )

    def __str__(self):
        return f"(ExperimentList {self.id}: experiments: {[(c[0], c[1]) for c in self.experiments]})"

    def __repr__(self):
        return f"<ExperimentList {self.id}>"


class ShiftTable:
    """An ``assigned_chemical_shifts`` saveframe: one assigned shift list.

    ``conditions`` is the ID of its sample condition list. ``experiments``
    holds one ``(Experiment_ID, Experiment_name, Sample_ID, Sample_state)``
    tuple per ``_Chem_shift_experiment`` row. ``shifts`` maps
    ``(Entity_assembly_ID, Entity_ID)`` to the ``_Atom_chem_shift`` rows of
    that chain, in deposited order, each a tuple of the fields
    ``_SHIFT_TUPLE_FIELDS`` names.
    """

    def __init__(self, sf):
        super().__init__()
        self.id = get_tag_vals(sf, "_Assigned_chem_shift_list.ID", indices=0)
        self.conditions = get_tag_vals(
            sf, "_Assigned_chem_shift_list.Sample_condition_list_ID", indices=0
        )
        # the referencing saveframe the list names; the re-referenced .str
        # file (trizod.io.str_writer) carries it on
        self.chem_shift_reference = get_tag_vals(
            sf,
            "_Assigned_chem_shift_list.Chem_shift_reference_ID",
            indices=0,
            default=None,
        )
        self.experiments = list(
            zip(
                get_tag_vals(sf, "_Chem_shift_experiment.Experiment_ID", default=[]),
                get_tag_vals(sf, "_Chem_shift_experiment.Experiment_name", default=[]),
                get_tag_vals(sf, "_Chem_shift_experiment.Sample_ID", default=[]),
                get_tag_vals(sf, "_Chem_shift_experiment.Sample_state", default=[]),
            )
        )
        self.shifts = list(
            zip(
                get_tag_vals(sf, "_Atom_chem_shift.Entity_assembly_ID", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Entity_ID", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Seq_ID", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Comp_ID", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Atom_ID", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Atom_type", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Val", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Val_err", default=[]),
                get_tag_vals(sf, "_Atom_chem_shift.Ambiguity_code", default=[]),
            )
        )
        shifts = {}
        for shift in self.shifts:
            shifts.setdefault((shift[0], shift[1]), []).append(shift)
        self.shifts = shifts

    def __str__(self):
        return f"(ShiftTable {self.id}: conditions {self.conditions}, shifts: {[(key, len(vals)) for key, vals in self.shifts.items()]})"

    def __repr__(self):
        return f"<ShiftTable {self.id}>"


def _by_unique_id(objs, noun, entry_id):
    """``{obj.id: obj}`` of parsed saveframes; ValueError when two share an ID."""
    ids = [obj.id for obj in objs]
    if len(ids) != len(set(ids)):
        log.error(
            "BMRB entry %s contains %s saveframes with non-unique ID", entry_id, noun
        )
        raise ValueError(f"non-unique {noun} IDs in {entry_id}")
    return {obj.id: obj for obj in objs}


#: ``_Citation.Class`` of the paper that reports the entry itself, as opposed
#: to a 'reference citation' (an earlier or background paper).
ENTRY_CITATION_CLASS = "entry citation"


def entry_citation(citations):
    """The entry's own citation saveframe: the first whose ``_Citation.Class``
    is 'entry citation', else the first in file order. 118 entries of the
    2026-11-11 snapshot list a 'reference citation' first (bmr15437, 16306)."""
    for sf in citations:
        cls = get_tag_vals(sf, "_Citation.Class", indices=0)
        if str(cls or "").strip().lower() == ENTRY_CITATION_CLASS:
            return sf
    return citations[0]


class BmrbEntry:
    """One parsed BMRB entry, ``bmr<ID>_3.str``.

    The entry-level text (``title``, ``details``, the method, and the
    ``citation_*`` fields of the entry citation) and the saveframes the
    pipeline reads, each keyed by its ID: ``assemblies``, ``entities``,
    ``chem_comps``, ``samples``, ``conditions`` and ``shift_tables``. The
    ``experiment_list`` is empty when none is deposited; ``experiment_dict``
    maps an experiment ID to its ``ExperimentList.experiments`` tuple.
    :meth:`get_peptide_shifts` links the shifts of each L-polypeptide chain to
    the rest. ``parser_version`` and ``source_sha256`` are part of the cache
    keys.

    Raises ``ValueError`` when the file is missing, holds no assembly, entity
    or chemical-shift saveframe, two saveframes of one category with the same
    ID, or more than one experiment list.
    """

    def __init__(self, id_, bmrb_dir):
        super().__init__()
        self.source = None
        # Which parser produced this object. The pickle cache re-parses any
        # entry stamped differently (pipeline.load_cached_entry), so a field
        # added here later can never be missing from a cached entry.
        self.parser_version = bmrb_parser_version()

        self.id = id_
        self.type = None
        self.title = None
        self.details = None
        self.exp_method = None
        self.exp_method_subtype = None
        self.struct_keywords = []
        self.citation_title = None
        self.citation_journal = None
        self.citation_PubMed_ID = None
        self.citation_DOI = None
        self.citation_keywords = []
        self.assemblies = {}
        self.entities = {}
        self.chem_comps = {}
        self.samples = {}
        self.conditions = {}
        self.experiment_list = ExperimentList()
        self.experiment_dict = {}
        self.shift_tables = {}

        fn3 = self._find_str_file(id_, bmrb_dir)
        self.source = str(fn3)
        # the contents parsed: part of the keys of the pickle and wSCS caches
        self.source_sha256 = file_sha256(fn3)
        entry = pynmrstar.Entry.from_file(str(fn3))
        self._read_entry_information(entry)
        self._read_entry_citation(entry)

        entry_assemblies = entry.get_saveframes_by_category("assembly")
        if len(entry_assemblies) == 0:
            log.error("BMRB entry %s contains no assembly information", id_)
            raise ValueError(f"no assembly information in {id_}")
        self.assemblies = _by_unique_id(
            [Assembly(sf) for sf in entry_assemblies], "assembly", id_
        )

        entry_entities = entry.get_saveframes_by_category("entity")
        if len(entry_entities) == 0:
            log.error("BMRB entry %s contains no entity information", id_)
            raise ValueError(f"no entity information in {id_}")
        self.entities = _by_unique_id(
            [Entity(sf) for sf in entry_entities], "entity", id_
        )

        # chem_comp saveframes are optional (only entries with non-polymer
        # components carry them) and their ID may be unset, so this is a
        # best-effort lookup table rather than a validated mapping.
        self.chem_comps = {}
        for sf in entry.get_saveframes_by_category("chem_comp"):
            comp = ChemComp(sf)
            if comp.id:
                self.chem_comps[comp.id] = comp

        entry_samples = entry.get_saveframes_by_category("sample")
        if len(entry_samples) == 0:
            log.warning("BMRB entry %s contains no sample information", id_)
        self.samples = _by_unique_id(
            [Sample(sf) for sf in entry_samples], "sample", id_
        )

        entry_conditions = entry.get_saveframes_by_category("sample_conditions")
        if len(entry_conditions) == 0:
            log.warning("BMRB entry %s contains no sample condition information", id_)
        self.conditions = _by_unique_id(
            [SampleConditions(sf) for sf in entry_conditions], "condition", id_
        )

        self._read_experiment_list(entry, id_)
        self._hand_down_zero_celsius_evidence()

        entry_shift_tables = entry.get_saveframes_by_category(
            "assigned_chemical_shifts"
        )
        if len(entry_shift_tables) == 0:
            log.error("BMRB entry %s contains no chemical shift information", id_)
            raise ValueError(f"no chemical shift data in {id_}")
        self.shift_tables = _by_unique_id(
            [ShiftTable(sf) for sf in entry_shift_tables], "shift table", id_
        )

    def _find_str_file(self, id_, bmrb_dir):
        """``bmr<ID>_3.str`` in ``<bmrb_dir>/bmr<ID>/``, else directly in
        ``bmrb_dir``; sets ``entry_path`` to the directory that holds it.
        ValueError when neither does."""
        self.entry_path = Path(bmrb_dir) / f"bmr{id_}"
        fn3 = self.entry_path / f"bmr{id_}_3.str"
        if not fn3.exists():
            log.debug(
                "Bio-Star file for BMRB entry %s not found in directory %s",
                id_,
                self.entry_path,
            )
            self.entry_path = Path(bmrb_dir)
            fn3 = self.entry_path / f"bmr{id_}_3.str"
            if not fn3.exists():
                log.error(
                    "Bio-Star file for BMRB entry %s not found, file %s does not exist",
                    id_,
                    fn3,
                )
                raise ValueError(f"file not found: {fn3}")
        return fn3

    def _read_entry_information(self, entry):
        """The ``entry_information`` saveframe: type, title, details, method and
        structure keywords (left at their defaults when it is absent)."""
        entry_information = entry.get_saveframes_by_category("entry_information")
        if entry_information:
            self.type = get_tag_vals(entry_information[0], "_Entry.Type", indices=0)
            self.title = get_tag_vals(entry_information[0], "_Entry.Title", indices=0)
            self.details = get_tag_vals(
                entry_information[0], "_Entry.Details", indices=0
            )
            self.exp_method = get_tag_vals(
                entry_information[0], "_Entry.Experimental_method", indices=0
            )
            self.exp_method_subtype = get_tag_vals(
                entry_information[0], "_Entry.Experimental_method_subtype", indices=0
            )
            self.struct_keywords = get_tag_vals(
                entry_information[0], "_Struct_keywords.Keywords", default=[]
            )

    def _read_entry_citation(self, entry):
        """The ``citation_*`` fields, from the entry citation, not the first in
        file order (:func:`entry_citation`)."""
        citations = entry.get_saveframes_by_category("citations")
        if citations:
            citation = entry_citation(citations)
            self.citation_title = get_tag_vals(citation, "_Citation.Title", indices=0)
            self.citation_journal = get_tag_vals(
                citation, "_Citation.Journal_abbrev", indices=0
            )
            self.citation_PubMed_ID = get_tag_vals(
                citation, "_Citation.PubMed_ID", indices=0
            )
            self.citation_DOI = get_tag_vals(citation, "_Citation.DOI", indices=0)
            self.citation_keywords = get_tag_vals(
                citation, "_Citation_keyword.Keyword", default=[]
            )

    def _read_experiment_list(self, entry, id_):
        """``experiment_list`` and ``experiment_dict``.

        The experiment list is optional evidence: get_peptide_shifts needs it
        only to resolve the Experiment_IDs a shift table cites. 28 entries of
        the 2026-11-11 snapshot deposit none (bmr6588, 6985) and are read with
        an empty one; no entry deposits several (ValueError).
        """
        entry_experiment_lists = entry.get_saveframes_by_category("experiment_list")
        if len(entry_experiment_lists) > 1:
            log.error(
                "BMRB entry %s contains more than one experiment list, "
                "currently not supported",
                id_,
            )
            raise ValueError(
                f"expected at most 1 experiment list in {id_}, "
                f"found {len(entry_experiment_lists)}"
            )
        if entry_experiment_lists:
            self.experiment_list = ExperimentList(entry_experiment_lists[0])
        else:
            log.warning("BMRB entry %s contains no experiment list", id_)
        self.experiment_dict = {e[0]: e for e in self.experiment_list.experiments}

    def _hand_down_zero_celsius_evidence(self):
        """Set ``zero_celsius_stated`` on the entry and on every condition list.

        A deposited 273 K is a placeholder unless the entry itself says 0 C
        (TEMPERATURE_PLACEHOLDER_VALUES). The evidence is entry-wide -- one
        sentence in the experiment list covers every condition list -- so it is
        decided here and handed down to each SampleConditions.
        """
        corroborating_texts = [self.details, self.experiment_list.details]
        corroborating_texts += [s.details for s in self.samples.values()]
        for cond in self.conditions.values():
            corroborating_texts += [cond.name, cond.framecode, cond.details]
        self.zero_celsius_stated = any(map(states_zero_celsius, corroborating_texts))
        for cond in self.conditions.values():
            cond.zero_celsius_stated = self.zero_celsius_stated

    def get_peptide_shifts(self):
        """The shifts of every L-polypeptide chain, with what they were
        measured in.

        Returns
        -------
        dict
            ``{(shift table ID, entity assembly ID, entity ID): (shifts,
            condition list ID, assembly ID, sample IDs)}``, in shift-table
            order. ``shifts`` are the chain's ``ShiftTable.shifts`` tuples;
            ``sample IDs`` those of :meth:`_referenced_sample_ids`, possibly
            empty.

        A shift table is skipped, with an error logged, when its condition
        list, a cited experiment or a cited sample is missing; a chain, when no
        assembly or more than one holds its entity assembly, or its entity or
        the entity's (polymer) type is missing. Chains of other entity or
        polymer types are left out silently.
        """
        peptide_shifts = {}
        for stID, st in self.shift_tables.items():
            condID = st.conditions
            if condID is None or condID not in self.conditions:
                log.error(
                    "skipping shift table %s due to missing conditions entry: %s",
                    stID,
                    condID,
                )
                continue
            sampleIDs = self._referenced_sample_ids(stID, st)
            if sampleIDs is None:
                continue
            for (entity_assemID, entityID), shifts in st.shifts.items():
                # The assemblies that hold this entity assembly. A row with an
                # empty Entity_ID tag is accepted unless that is ambiguous.
                assemID = [
                    (self.assemblies[assem].id, e[1])
                    for assem in self.assemblies
                    for e in self.assemblies[assem].entities
                    if e[0] == entity_assemID and e[1] in ["", None, entityID]
                ]
                if len(assemID) > 1:
                    # if so, enforce same entityID
                    # should be extremely rare, only few entries have multiple assemblies...
                    log.info(
                        "ambiguity with respect to correct assemly, enforcing "
                        "matching, non-empty entityID"
                    )
                    assemID = [
                        (self.assemblies[assem].id, e[1])
                        for assem in self.assemblies
                        for e in self.assemblies[assem].entities
                        if e[0] == entity_assemID and e[1] == entityID
                    ]
                    if len(assemID) > 1:
                        log.error(
                            "skipping shifts for entity %s due to ambiguity with "
                            "respect to correct assemly: %s",
                            entityID,
                            assemID,
                        )
                        continue
                if len(assemID) == 0:
                    log.error(
                        "skipping shift table %s, could not associate it with any "
                        "assembly",
                        stID,
                    )
                    continue
                assemID, entityID_ = assemID[0]
                if entityID_ != entityID:
                    log.warning(
                        "Unambiguously using assembly %s with empty entityID tag for "
                        "assembly entity %s, assuming it is %s",
                        assemID,
                        entity_assemID,
                        entityID,
                    )

                if entity_assemID is None or entity_assemID not in [
                    e[0]
                    for assem in self.assemblies
                    for e in self.assemblies[assem].entities
                ]:
                    log.error(
                        "skipping shifts for entity %s due to missing assembly "
                        "entity entry: %s",
                        entityID,
                        entity_assemID,
                    )
                    continue
                if entityID is None or entityID not in self.entities:
                    log.error(
                        "skipping shifts for assembly %s due to missing entity "
                        "entry: %s",
                        entity_assemID,
                        entityID,
                    )
                    continue
                entity = self.entities[entityID]
                if not entity.type:
                    log.error(
                        "skipping shifts for assembly %s due to missing entity "
                        "type: %s",
                        entity_assemID,
                        entityID,
                    )
                    continue
                if entity.type == "polymer":
                    if not entity.polymer_type:
                        log.error(
                            "skipping shifts for assembly %s due to missing "
                            "polymer type for entity: %s",
                            entity_assemID,
                            entityID,
                        )
                        continue
                    if entity.polymer_type == "polypeptide(L)":
                        peptide_shifts[(stID, entity_assemID, entityID)] = (
                            shifts,
                            condID,
                            assemID,
                            sampleIDs,
                        )
        return peptide_shifts

    def _referenced_sample_ids(self, stID, st):
        """The IDs (stripped) of the samples the shift table ``st`` was measured
        in: its ``_Chem_shift_experiment.Sample_ID`` values, else the samples
        of the experiments it cites. Empty, with a warning, when it names none.

        None, with an error logged, when it cites an experiment the experiment
        list lacks, or a sample the entry lacks: the caller skips the table. An
        entry without an experiment list cannot resolve a cited Experiment_ID,
        so the citation is ignored there.
        """
        exp_missing = False
        sampleIDs = []
        experimentIDs = []
        for eID, _, sID, _ in st.experiments:
            # An entry without experiments (no experiment list) cannot
            # resolve a cited Experiment_ID; its Sample_ID still counts.
            if eID and self.experiment_dict:
                if eID not in self.experiment_dict:
                    exp_missing = True
                    break
                experimentIDs.append(eID)
            if sID:
                sampleIDs.append(sID)
        if exp_missing:
            log.error(
                "skipping shift table %s due to missing experiment entry: %s",
                stID,
                eID,
            )
            return None
        if len(sampleIDs) == 0:
            log.debug(
                "missing sample ID references in shift table, trying to retrive "
                "from list of experiment IDs"
            )
            sampleIDs = [self.experiment_dict[eID][3] for eID in experimentIDs]
        sampleIDs = set(sampleIDs)
        sample_missing = False
        for sID in sampleIDs:
            if sID and sID not in self.samples:
                sample_missing = True
                break
        if sample_missing:
            # conservatively reject entries with false links to non-existing samples
            log.error("skipping shift table %s, sample ID %s unknown.", stID, sID)
            return None
        sampleIDs = [sID.strip() for sID in set(sampleIDs) if sID in self.samples]
        if not sampleIDs:
            # do not require link to samples - only necessary if filtered for cosolvents
            log.warning("sample ID(s) unknown for shift table %s.", stID)
        return sampleIDs

    def __str__(self):
        def pplist(items):
            if len(items) == 0:
                return "[]"
            if len(items) == 1:
                return f"[{items[0]!s}]"
            return "[\n    " + "\n    ".join([str(e) for e in items]) + "\n]"

        return f"bmr{self.id}:\n" + "\n  ".join(
            [
                f"id = {self.id}",
                f"citation_title = {self.citation_title}",
                f"citation_journal = {self.citation_journal}",
                f"citation_PubMed_ID = {self.citation_PubMed_ID}",
                f"citation_DOI = {self.citation_DOI}",
                f"citation_keywords = {self.citation_keywords}",
                f"assemblies = {pplist(list(self.assemblies.values()))}",
                f"entities = {pplist(list(self.entities.values()))}",
                f"samples = {pplist(list(self.samples.values()))}",
                f"conditions = {pplist(list(self.conditions.values()))}",
                f"shifts = {pplist(list(self.shift_tables.values()))}",
            ]
        )

    def __repr__(self):
        return f"<bmr{self.id}>"


#: The stereo-split partners of the ``BACKBONE_ATOMS`` slots: deposited
#: separately, averaged into ``HA``/``HB`` by ``get_valid_bbshifts`` below. One
#: definition because five call sites have to agree on it -- the shift-array
#: column order under ``--no-shift-averaging``, the published ``is_backbone``
#: partition, and the Parquet atom list all read from here.
BB_EXTRA_ATOM_IDS = ["HA2", "HA3", "HB1", "HB2", "HB3"]


#: The fields of one ``ShiftTable.shifts`` tuple, in order, as named in the
#: frame :func:`_canonical_shift_frame` returns.
_SHIFT_TUPLE_FIELDS = [
    "entity_assemID",  # _Atom_chem_shift.Entity_assembly_ID
    "entityID",  # _Atom_chem_shift.Entity_ID
    "seq_id",  # _Atom_chem_shift.Seq_ID
    "comp_id",  # _Atom_chem_shift.Comp_ID
    "atom_id",  # _Atom_chem_shift.Atom_ID
    "atom_type",  # _Atom_chem_shift.Atom_type
    "val_ppm",  # _Atom_chem_shift.Val
    "val_err_ppm",  # _Atom_chem_shift.Val_err
    "ambiguity_code",  # _Atom_chem_shift.Ambiguity_code
]


def _canonical_shift_frame(shifts, seq):
    """The shifts of one chain on its canonical residues, checked against the
    chain's sequence ``seq``; None when the table fails a guard.

    The guards both readers share (:func:`get_valid_bbshifts`,
    :func:`get_deposited_shifts`): every ``Seq_ID`` an integer in
    ``[1, len(seq)]``, every canonical ``Comp_ID`` equal to ``seq[seq_id - 1]``
    and every value a number. Shifts on other residues and groups are left
    out. ``val_ppm`` is float, ``val_err_ppm`` float with NaN for a missing or
    non-numeric error (never a reason to drop the table), and
    ``ambiguity_code`` the deposited string.
    """
    df = pd.DataFrame(shifts, columns=_SHIFT_TUPLE_FIELDS)
    try:
        df["seq_id"] = df["seq_id"].astype(int)
        valid_seq_ids = bool(np.all(df["seq_id"] >= 1))  # Seq_ID is 1-based
    except ValueError:
        valid_seq_ids = False
    if not valid_seq_ids:
        log.error("conversion to integer failed for at least one position index")
        return None
    if np.any(df["seq_id"] > len(seq)):
        log.error("shift array sequence longer than polymer sequence")
        return None
    # only canonical residues, and they must match the sequence. .map() and a
    # positional take, not .replace(dict): pandas runs one masked pass per dict
    # key, so .replace(dict(enumerate(seq))) is O(rows x len(seq)), ~11x slower
    # on a whole table. Neither lookup can miss: comp_id is filtered to AA3TO1
    # keys and seq_id is pinned to [1, len(seq)] above.
    df = df.loc[df["comp_id"].isin(AA3TO1.keys())]
    aa1 = df["comp_id"].map(AA3TO1).to_numpy()
    if np.any(aa1 != np.array(list(seq))[df["seq_id"].to_numpy() - 1]):
        log.error("canonical amino acid mismatch between sequence and shift array")
        return None
    try:
        df["val_ppm"] = df["val_ppm"].astype(float)  # throws on failed conversion
    except ValueError:
        log.error("conversion to float failed for at least one shift value")
        return None
    df["val_err_ppm"] = pd.to_numeric(df["val_err_ppm"], errors="coerce")
    return df


#: Deposited ambiguity codes the scorer reads: 1 (unique), 2 (geminal or
#: methyl partners, averaged below), or none deposited ("" after
#: ``get_tag_vals``; "." kept for safety). Every other code is dropped,
#: including 0, which is outside the dictionary (209 released backbone rows).
SCORED_AMBIGUITY_CODES = ("1", "2", "", ".")


def get_valid_bbshifts(shifts, seq, filter_amb=True, max_err=1.3, averaging=True):
    """The backbone shifts of one chain the scorer reads, as ``(values, mask)``
    arrays of shape ``(len(seq), len(BACKBONE_ATOMS))``; None when the table
    fails a guard of :func:`_canonical_shift_frame`, holds an unexpected atom
    on a canonical residue, or two different values for one atom.

    ``max_err``: drop values whose deposited error is larger (a missing or
    non-numeric error is kept); falsy keeps all. ``filter_amb``: keep only the
    ``SCORED_AMBIGUITY_CODES``. ``averaging``: degenerate partners (Gly
    HA2/HA3, HB2/HB3, Ala HB1-3) are averaged into ``HA``/``HB``; without it
    the arrays have one column per atom of ``BACKBONE_ATOMS +
    BB_EXTRA_ATOM_IDS``.
    """
    bb_atm_ids = BACKBONE_ATOMS[:]
    df = _canonical_shift_frame(shifts, seq)
    if df is None:
        return None
    # filter data with large measurement errors
    if max_err:
        df = df.loc[(df["val_err_ppm"] <= max_err) | pd.isna(df["val_err_ppm"])]
    if filter_amb:
        df = df.loc[df["ambiguity_code"].isin(SCORED_AMBIGUITY_CODES)]
    # filter non-backbone atoms
    df = df.loc[df["atom_id"].isin(bb_atm_ids + BB_EXTRA_ATOM_IDS)]
    df["pos"] = df["seq_id"] - 1
    df["atm_id_single"] = df["atom_id"]
    # degenerate partners share one slot: HB2/HB3 (Ala: HB1-3) -> HB, Gly
    # HA2/HA3 -> HA. A partner left without a slot (HA2 outside Gly, HB1
    # outside Ala) rejects the table.
    df.loc[
        (df["comp_id"] != "ALA") & df["atom_id"].isin(["HB2", "HB3"]), "atm_id_single"
    ] = "HB"
    df.loc[
        (df["comp_id"] == "ALA") & df["atom_id"].isin(["HB1", "HB2", "HB3"]),
        "atm_id_single",
    ] = "HB"
    df.loc[
        (df["comp_id"] == "GLY") & df["atom_id"].isin(["HA2", "HA3"]), "atm_id_single"
    ] = "HA"
    if np.any(~df["atm_id_single"].isin(bb_atm_ids)):
        log.error("found unexpected shift for a canonical amino acid in shift table")
        return None
    # duplicated shifts
    dupl = df[
        ["pos", "atm_id_single", "atom_id", "val_ppm", "val_err_ppm"]
    ].duplicated()  # identical rows
    if np.any(dupl):
        log.warning("multiple identical shifts found for the same position and atom_id")
    df = df.loc[~dupl]
    # conflicting data
    conflicting = df[["pos", "atm_id_single", "atom_id"]].duplicated(keep=False)
    if np.any(conflicting):
        log.error("multiple shifts found for the same position and atom_id")
        return None
    # averaging
    if averaging:
        df = df.groupby(["pos", "atm_id_single"])[["val_ppm"]].agg("mean").reset_index()
    else:
        df["atm_id_single"] = df["atom_id"]
        bb_atm_ids = bb_atm_ids + BB_EXTRA_ATOM_IDS
    bbshifts_arr = np.zeros(shape=(len(seq), len(bb_atm_ids)))
    bbshifts_mask = np.full(shape=(len(seq), len(bb_atm_ids)), fill_value=False)
    for i, atm_id in enumerate(bb_atm_ids):
        sel = df["atm_id_single"] == atm_id
        bbshifts_arr[df.loc[sel, "pos"], i] = df.loc[sel, "val_ppm"]
        bbshifts_mask[df.loc[sel, "pos"], i] = True
    return bbshifts_arr, bbshifts_mask


# Atom IDs consumed by get_valid_bbshifts(). Everything else in a deposition is
# side chain, so `is_backbone` below partitions the table on this set exactly.
BB_ATOM_IDS = frozenset(BACKBONE_ATOMS + BB_EXTRA_ATOM_IDS)

SHIFT_COLUMNS = [
    "seq_id",
    "comp_id",
    "atom_id",
    "atom_type",
    "val_ppm",
    "val_err_ppm",
    "ambiguity_code",
    "is_backbone",
]

#: The side-chain-only view: the same columns minus the partition flag.
SIDECHAIN_COLUMNS = [c for c in SHIFT_COLUMNS if c != "is_backbone"]

#: Deposited ambiguity codes kept as data: every single digit. The NMR-STAR
#: dictionary defines 1-6 and 9; 0 is deposited too (mostly Ala HB1-3 and
#: Ser/Gln HB pairs) and kept, so that a null code means none was deposited,
#: as it does for the scorer (``SCORED_AMBIGUITY_CODES``). Anything else
#: becomes null: non-numeric text, and two '11' typos on released chains
#: (27967_1_1_1 C, 34041_1_1_1 H), which the scorer drops.
DEPOSITED_AMBIGUITY_CODES = range(10)


def get_deposited_shifts(shifts, seq):
    """Return every assigned chemical shift **on a canonical residue** of one
    chain, as deposited.

    A parallel read of the same ``ShiftTable.shifts`` tuples
    :func:`get_valid_bbshifts` consumes, keeping backbone *and* side-chain
    values (11,839,037 over the 16,851 chains of release 2026-08, of which
    8,380,186 are backbone). The backbone read is untouched, so scoring is
    unaffected.

    Not **every** deposited value: the ``Comp_ID in AA3TO1`` guard drops
    shifts on non-canonical residues and groups, because ``seq_id`` is only a
    usable join key into the released ``sequence`` for a residue that sequence
    actually names. Measured on release 2026-08 that is 16,502 of 11,855,542
    values (0.139 %), on 290 distinct ``Comp_ID``s across 1,050 chains, and it
    is systematic rather than random: the PTMs (SEP, TPO, PTR, TYS, HYP, ALY,
    MLY, M3L), the non-standard residues (ORN, AIB, ABA, NLE, DPR, PCA, MLE,
    DAL) and the terminal or lipid groups (ACE, NH2, MYR) — i.e. exactly what a
    PTM-interested consumer would come looking for.

    The sequence-consistency guards are the backbone read's
    (:func:`_canonical_shift_frame`), because ``seq_id`` is only a usable join
    key if ``seq[seq_id - 1]`` really is the residue named by ``comp_id``. The
    three backbone *quality* filters are deliberately **not** applied:

    * no atom whitelist — the whitelist is published as the ``is_backbone``
      column instead of as a deletion, so a consumer filters in one line;
    * no ``max_err <= 1.3`` cut — the deposited error ships as a column;
    * no ambiguity whitelist — the backbone rule (``1``/``2``/empty) would drop
      85,831 aromatic ring-degenerate (code 3) values alone.
      ``ambiguity_code`` ships as data (``DEPOSITED_AMBIGUITY_CODES``).

    Values are **as deposited**: no re-referencing or offset correction of any
    kind is applied here. :func:`trizod.shifts.annotate_offsets` adds the
    corrected column beside them.

    Args:
        shifts: list of ``ShiftTable.shifts`` tuples for one chain.
        seq: the polymer sequence of that chain (one-letter code).

    Returns:
        ``DataFrame`` with columns ``seq_id`` (1-based, as deposited),
        ``comp_id``, ``atom_id``, ``atom_type``, ``val_ppm``, ``val_err_ppm``,
        ``ambiguity_code`` (nullable ``Int8``) and ``is_backbone``, sorted by
        ``(seq_id, atom_id)``; or ``None`` when the table fails a
        sequence-consistency guard.
    """
    df = _canonical_shift_frame(shifts, seq)
    if df is None:
        return None
    # non-numeric codes become NA, which is intended: they are carried as
    # metadata and must never abort the extraction
    ambc = pd.to_numeric(df["ambiguity_code"], errors="coerce")
    df["ambiguity_code"] = ambc.where(ambc.isin(DEPOSITED_AMBIGUITY_CODES)).astype(
        "Int8"
    )
    df["is_backbone"] = df["atom_id"].isin(BB_ATOM_IDS)
    # identical rows are redundant re-statements of one measurement; rows that
    # differ in any field are kept (3 corpus-wide, all in one chain, same value
    # deposited twice under different ambiguity codes) -- the long table can
    # represent them and rejecting the chain outright would lose far more
    dupl = df[SHIFT_COLUMNS].duplicated()
    if np.any(dupl):
        log.warning("multiple identical shifts found for the same position and atom_id")
        df = df.loc[~dupl]
    if np.any(df[["seq_id", "atom_id"]].duplicated(keep=False)):
        log.warning("conflicting shifts found for the same position and atom_id")
    df = df[SHIFT_COLUMNS].sort_values(["seq_id", "atom_id"], kind="stable")
    return df.reset_index(drop=True)


def get_sidechain_shifts(shifts, seq):
    """The ``~is_backbone`` slice of :func:`get_deposited_shifts`.

    Kept as its own entry point for the side-chain coverage analysis, which
    counts assignments against a per-residue side-chain atom inventory; the
    released table carries both halves and the flag instead.
    """
    df = get_deposited_shifts(shifts, seq)
    if df is None:
        return None
    return df.loc[~df["is_backbone"], SIDECHAIN_COLUMNS].reset_index(drop=True)
