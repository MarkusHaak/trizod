"""Molecular-composition classifier regressions (``trizod.dataset.composition``).

Covers the four defects found in the August 2026 review of the classifier (PR #24):

* ``has_metal`` was dead code — no ``_Entity.Type`` ever starts with ``metal``
  (histogram over 21,842 entity records: polymer 18,897 / non-polymer 2,926 /
  water 16 / null 1 / D-SACCHARIDE 1 / SACCHARIDE 1).
* ``has_nucleic`` missed ``polydeoxyribonucleotide/polyribonucleotide hybrid``.
* a ``water`` entity in the assembly made protein-only depositions look bound.
* homo-oligomers were invisible, and the naive "one entity on N assembly rows"
  rule mislabels conformer depositions (bmr15711 apoSOD1, bmr19104, bmr51492).

Real entries are used wherever a real entry exists; every assertion below was
checked against the raw ``bmr<id>_3.str`` tags first.
"""

import pickle
from types import SimpleNamespace

import pytest

from tests._stubs import stub_entry
from tests.conftest import BMRB_DIR, requires_bmrb_data
from trizod.bmrb.bmrb import EntityAssemblyRow
from trizod.dataset import composition as comp
from trizod.provenance import bmrb_parser_version


def load_entry(entry_id):
    """Parse a raw BMRB entry, skipping if that entry is not on disk."""
    from trizod.bmrb import bmrb

    entry_dir = BMRB_DIR / f"bmr{entry_id}"
    if not entry_dir.exists():
        pytest.skip(f"BMRB {entry_id} not available in BMRB_DIR")
    return bmrb.BmrbEntry(str(entry_id), entry_dir)


# --------------------------------------------------------------------------- #
# _Chem_comp.Formula parsing — the primary metal rule
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("formula", "elements"),
    [
        ("Zn", {"Zn"}),
        ("Zn 2", {"Zn"}),  # trailing charge token, bmr-observed for ZN
        ("'Zn 2'", {"Zn"}),  # raw NMR-STAR quoting
        ("CA1", {"Ca"}),  # all-caps + count, comp CA_2+
        ("DY", {"Dy"}),  # all-caps two-letter symbol
        ("TM", {"Tm"}),
        ("C N", {"C", "N"}),  # cyanide — NOT cobalt+nitrogen
        ("C O", {"C", "O"}),  # carbon monoxide — NOT cobalt
        ("N3", {"N"}),  # azide — NOT nobelium
        ("Cl", {"Cl"}),
        ("H2 O", {"H", "O"}),
        ("Fe2 S2", {"Fe", "S"}),
        ("C34 H32 Fe N4 O4", {"C", "H", "Fe", "N", "O"}),  # HEM
        ("C10 H16 N5 O13 P3", {"C", "H", "N", "O", "P"}),  # ATP
        ("C42 H70 O35", {"C", "H", "O"}),  # BCD
    ],
)
def test_parse_formula_elements(formula, elements):
    assert comp.parse_formula_elements(formula) == frozenset(elements)


@pytest.mark.parametrize("formula", [None, "", ".", "-", "X", "C16PN?"])
def test_parse_formula_elements_unresolvable(formula):
    assert comp.parse_formula_elements(formula) is None


@pytest.mark.parametrize("formula", ["Zn", "Zn 2", "CA1", "Mg", "Fe", "K", "Na", "DY"])
def test_bare_metal_formula_is_a_metal_ion(formula):
    assert comp.classify_metal(formula) == comp.METAL_ION


@pytest.mark.parametrize(
    "formula",
    ["C34 H32 Fe N4 O4", "Fe2 S2", "Fe4 S4", "Al F4", "Be F3", "O4 Re", "Mo O4"],
)
def test_metal_bearing_compound_is_a_cofactor_not_an_ion(formula):
    """HEM/HEC/FES/ALF contain a metal but are not bare metal ions.

    Documented split: ``has_metal_ion`` means "the ligand IS a metal", and
    ``has_metal_cofactor`` means "the ligand CONTAINS a metal". ``has_metal``
    is the union, so HEM counts as metal-bearing but not as a metal ion.
    """
    assert comp.classify_metal(formula) == comp.METAL_COFACTOR


@pytest.mark.parametrize("formula", ["C N", "C O", "N3", "Cl", "H2 O", "C42 H70 O35"])
def test_non_metal_formula_is_not_a_metal(formula):
    assert comp.classify_metal(formula) is None


def test_nucleic_polymer_types_cover_every_corpus_value():
    """Enumerated over bmrb_meta.jsonl (16,963 entries, 21,842 entity records).

    Observed ``_Entity.Polymer_type`` values: polypeptide(L) 17,282 · None 2,949 ·
    polydeoxyribonucleotide 845 · polyribonucleotide 672 · polypeptide(D) 27 ·
    polysaccharide(D) 25 · cyclic-pseudo-peptide 17 ·
    polydeoxyribonucleotide/polyribonucleotide hybrid 16 · other 9.
    """
    assert len(comp.NUCLEIC_POLYMER_TYPES) == 3
    for nucleic in (
        "polydeoxyribonucleotide",
        "polyribonucleotide",
        "polydeoxyribonucleotide/polyribonucleotide hybrid",
    ):
        assert nucleic in comp.NUCLEIC_POLYMER_TYPES
    for non_nucleic in (
        "polypeptide(L)",
        "polypeptide(D)",
        "polysaccharide(D)",
        "cyclic-pseudo-peptide",
        "other",
        "",
    ):
        assert non_nucleic not in comp.NUCLEIC_POLYMER_TYPES


# --------------------------------------------------------------------------- #
# copy-count derivation — unit level
# --------------------------------------------------------------------------- #


def _row(rid, name="", state="native", isomer="no", meq="", details=""):
    return EntityAssemblyRow(
        id=str(rid),
        name=name,
        entity_id="1",
        entity_label="$e",
        physical_state=state,
        conformational_isomer=isomer,
        magnetic_equivalence_group=meq,
        details=details,
    )


def test_single_row_is_one_copy():
    assert comp.derive_copy_count([_row(1)]) == 1


def test_repeated_rows_in_one_state_are_copies():
    assert comp.derive_copy_count([_row(1, "chain A"), _row(2, "chain B")]) == 2


def test_magnetic_equivalence_group_wins_over_row_count():
    rows = [_row(i, meq=m) for i, m in enumerate(["1", "1", "2", "2"], start=1)]
    assert comp.derive_copy_count(rows) == 2


def test_all_singleton_magnetic_equivalence_groups_are_not_one_copy():
    """Distinct codes on every row mean the chains are magnetically INEQUIVALENT
    -- an asymmetric multimer (bmr26708 'NEMO 1'/'NEMO 2') -- not a monomer. The
    tag never states a count, so rule (a) has to fall through to the row count."""
    rows = [_row(1, "NEMO 1", meq="1"), _row(2, "NEMO 2", meq="2")]
    assert comp.derive_copy_count(rows) == 2


def test_conformer_replicates_report_the_group_size_not_the_group_count():
    """bmr6743 CcdA — 3 conformers x 2 chains, codes 1/1/2/2/3/3: a dimer, so the
    largest group (2) is the answer. Guards the fall-through above against the
    tempting `len(set(groups))` reading, which would invent a trimer here."""
    rows = [
        _row(i, f"CcdA conformer {c}, chain {n}", meq=m)
        for i, (c, n, m) in enumerate(
            [("a", 1, "1"), ("a", 2, "1"), ("b", 1, "2"),
             ("b", 2, "2"), ("c", 1, "3"), ("c", 2, "3")],
            start=1,
        )
    ]  # fmt: skip
    assert comp.derive_copy_count(rows) == 2


def test_partial_magnetic_equivalence_group_is_ignored():
    """Rule (a) needs the code on EVERY row; a half-filled column proves nothing."""
    rows = [_row(1, "chain A", meq="1"), _row(2, "chain B", meq="")]
    assert comp.derive_copy_count(rows) == 2


def test_rows_spanning_two_physical_states_are_not_copies():
    rows = [_row(1, state="native"), _row(2, state="unfolded")]
    assert comp.derive_copy_count(rows) == 1


def test_conformer_named_rows_are_not_copies():
    rows = [_row(1, "monomer, cis conformer"), _row(2, "monomer, trans conformer")]
    assert comp.derive_copy_count(rows) == 1


def test_conformer_noun_in_details_demotes():
    rows = [_row(1, "chain A", details="major conformer"), _row(2, "chain B")]
    assert comp.derive_copy_count(rows) == 1


@pytest.mark.parametrize(
    "rows",
    [
        # bmr26852: the verb 'forms' in the Details
        [
            _row(i, f"VirB8p subunit, {i}", details="VirB8 forms a homodimer.")
            for i in (1, 2)
        ],
        # bmr52522
        [
            _row(1, "hSTING, subunit 1", details="forms a homodimer with subunit 2"),
            _row(2, "hSTING, subunit 2", details="forms a homodimer with subunit 1"),
        ],
    ],
)
def test_the_verb_form_does_not_demote(rows):
    assert comp.derive_copy_count(rows) == 2


def test_apo_form_in_a_name_does_not_demote():
    """bmr18472 'Apo form gt CsoR, 1' .. '4': 'form' names the state of all
    four copies, no conformer."""
    rows = [_row(i, f"Apo form gt CsoR, {i}") for i in range(1, 5)]
    assert comp.derive_copy_count(rows) == 4


def test_the_verb_form_on_one_row_does_not_collapse_the_others():
    """bmr27317: '240 copies of Cp149 form the capsid.' on the first of four rows."""
    rows = [_row(1, "Cp149, 1", details="240 copies of Cp149 form the capsid.")]
    rows += [_row(i, f"Cp149, {i}") for i in (2, 3, 4)]
    assert comp.derive_copy_count(rows) == 4


def test_copies_are_counted_per_conformer():
    """bmr26994: two chains in each of the trans and cis forms is a dimer."""
    rows = [
        _row(1, "HSP27 trans, chain 1"),
        _row(2, "HSP27 trans, chain 2"),
        _row(3, "HSP27 cis, chain 1", details="P194 is in the cis form"),
        _row(4, "HSP27 cis, chain 2", details="P194 is in the cis form"),
    ]
    assert comp.derive_copy_count(rows) == 2


def test_a_folded_dimer_beside_unfolded_monomers_is_a_dimer():
    """bmr50421 HdeA: a folded dimer and two unfolded monomer conformers."""
    rows = [
        _row(1, "HdeA dimer, chain 1, folded state"),
        _row(2, "HdeA dimer, chain 2, folded state"),
        _row(3, "HdeA monomer, conformer 1, unfolded state"),
        _row(4, "HdeA monomer, conformer 2, unfolded state"),
    ]
    assert comp.derive_copy_count(rows) == 2


def test_conformers_sharing_a_magnetic_group_are_one_copy():
    """bmr7056: 'DPDE-trans' and 'DPDE-cis' carry the same group code 1."""
    rows = [
        _row(1, "DPDE-trans", meq="1", details="Pro3 in the trans form (75 %)"),
        _row(2, "DPDE-cis", meq="1", details="Pro3 in the cis form (25 %)"),
    ]
    assert comp.derive_copy_count(rows) == 1


def test_a_shared_statement_that_the_rows_are_conformers_demotes():
    """bmr25146: 'Chains A and B represent two conformers ...' on both rows."""
    note = "Chains A and B represent two conformers of residues 16-19."
    rows = [
        _row(1, "htt, Chain A", details=note),
        _row(2, "htt, Chain B", details=note),
    ]
    assert comp.derive_copy_count(rows) == 1


@pytest.mark.parametrize(
    "rows",
    [
        # bmr52628: the Details name the conformation of each row
        [
            _row(1, "p14ARF (state 1)", details="open conformation"),
            _row(2, "p14ARF (state 2)", details="closed conformation"),
        ],
        # bmr51492
        [_row(1, "TDP-43, form A"), _row(2, "TDP-43, form B")],
    ],
)
def test_differently_named_conformers_are_one_copy(rows):
    assert comp.derive_copy_count(rows) == 1


def test_a_trans_word_in_a_protein_name_does_not_demote():
    rows = [_row(i, f"Tat trans-activator, chain {c}") for i, c in ((1, "A"), (2, "B"))]
    assert comp.derive_copy_count(rows) == 2


# --------------------------------------------------------------------------- #
# partners an assembly declares without an entity (bug43)
# --------------------------------------------------------------------------- #


def test_declared_partners_counts_assembly_ligands_metals_and_bare_rows():
    entry = stub_entry(
        assembly_rows=[
            _row(1, "thrombin"),
            EntityAssemblyRow("2", "PPACK", "", "", "native", "no", "", ""),
        ]
    )
    entry.assemblies["1"].organic_ligands = "1"
    entry.assemblies["1"].metal_ions = "2"
    assert comp.declared_partners(entry) == {
        "declared_organic_ligands": 1,
        "declared_metal_ions": 2,
        "assembly_rows_without_entity": 1,
    }


def test_declared_partners_reads_unset_counts_as_zero():
    entry = stub_entry(assembly_rows=[_row(1, "protein")])
    assert comp.declared_partners(entry) == {
        "declared_organic_ligands": 0,
        "declared_metal_ions": 0,
        "assembly_rows_without_entity": 0,
    }


# --------------------------------------------------------------------------- #
# oligomer metadata — real entries
# --------------------------------------------------------------------------- #


@requires_bmrb_data
def test_apo_sod1_conformers_are_not_oligomeric():
    """bmr15711 — "Backbone chemical shift assignements for monomeric apoSOD1".

    Two ``_Entity_assembly`` rows, both ``native``, named "chain 1, proline cis
    conformer" / "chain 2, proline trans conformer"; ``Conformational_isomer``
    is ``no`` on both, so the name tokens are the only usable signal. This chain
    is in the published ``test_chezod117`` split — a naive rule labels it a dimer.
    """
    out = comp.detect_bound(load_entry(15711))
    assert out["n_entity_assembly_rows"] == 2
    assert out["n_copies"] == 1
    assert out["is_bound"] is False


@requires_bmrb_data
def test_two_native_one_unfolded_rows_are_not_oligomeric():
    """bmr19104 — 3 rows, states native/unfolded/native (published train row)."""
    out = comp.detect_bound(load_entry(19104))
    assert out["n_entity_assembly_rows"] == 3
    assert out["n_copies"] == 1
    assert out["has_conformational_isomer"] is True


@requires_bmrb_data
def test_named_forms_are_not_oligomeric():
    """bmr51492 — "TDP-43, form A" / "form B", both ``partially disordered``."""
    out = comp.detect_bound(load_entry(51492))
    assert out["n_entity_assembly_rows"] == 2
    assert out["n_copies"] == 1


@requires_bmrb_data
def test_genuine_homodimer_reports_two_copies():
    """bmr6851 — "Solution Structure of the human homodimeric DNA repair protein
    XPF": rows "XPF dimer protein unit A"/"unit B", both native, no meq code."""
    out = comp.detect_bound(load_entry(6851))
    assert out["n_entities"] == 1  # unchanged meaning: distinct Entity records
    assert out["n_entity_assembly_rows"] == 2
    assert out["n_copies"] == 2


@requires_bmrb_data
def test_conformational_isomer_tag_alone_does_not_demote():
    """bmr53193 — asymmetric PF4 tetramer: 4 native rows, all with
    ``Conformational_isomer = yes``, named "PF4 tetramer, chain A".."chain D".
    The tag is set on genuine oligomers too, so it must not demote on its own."""
    out = comp.detect_bound(load_entry(53193))
    assert out["n_entity_assembly_rows"] == 4
    assert out["n_copies"] == 4
    assert out["has_conformational_isomer"] is True


@requires_bmrb_data
def test_magnetic_equivalence_group_beats_row_count_on_il10():
    """bmr19377 — IL-10 dimer deposited as 3 rows with meq codes 1/1/2; the third
    row is a second signal of the N-terminus, not a third protomer. Published
    ``test_trizod`` row, so the naive count of 3 is visible in the release."""
    out = comp.detect_bound(load_entry(19377))
    assert out["n_entity_assembly_rows"] == 3
    assert out["n_copies"] == 2


@requires_bmrb_data
def test_groes_heptamer_reports_seven_copies():
    """bmr7091 — 7 GroES subunits, meq code 1 on all of them."""
    out = comp.detect_bound(load_entry(7091))
    assert out["n_entity_assembly_rows"] == 7
    assert out["n_copies"] == 7


# --------------------------------------------------------------------------- #
# nucleic acids, metals, ligands, water — real entries
# --------------------------------------------------------------------------- #


@requires_bmrb_data
def test_hybrid_polymer_type_counts_as_nucleic():
    """bmr17351 — ``polydeoxyribonucleotide/polyribonucleotide hybrid``.

    16 entity records in 14 entries carry the hybrid type; 8 flip
    ``has_nucleic`` and 4 flip ``is_bound`` (17351, 19226, 30184, 34228).
    """
    out = comp.detect_bound(load_entry(17351))
    assert out["has_nucleic"] is True
    assert out["is_bound"] is True


@requires_bmrb_data
def test_metal_ion_resolved_from_chem_comp_formula():
    """bmr6191 — SecA + a ZN non-polymer entity; ``_Chem_comp.Formula`` is ``Zn``.

    ``_Entity.Type`` is ``non-polymer``, never ``metal``, which is why the old
    ``startswith("metal")`` rule was False on all 16,963 entries.
    """
    out = comp.detect_bound(load_entry(6191))
    assert out["has_metal"] is True
    assert out["has_metal_ion"] is True
    assert out["has_metal_cofactor"] is False
    assert out["metal_comp_ids"] == "ZN"
    assert out["ligand_comp_ids"] == "ZN"


@requires_bmrb_data
def test_heme_is_a_metal_cofactor_not_a_metal_ion():
    """bmr16307 — GlbN + HEM, ``_Chem_comp.Formula = 'C34 H32 Fe N4 O4'``."""
    out = comp.detect_bound(load_entry(16307))
    assert out["has_metal"] is True
    assert out["has_metal_ion"] is False
    assert out["has_metal_cofactor"] is True
    assert out["metal_comp_ids"] == "HEM"


@requires_bmrb_data
def test_non_metal_ligands_are_listed_but_not_metal():
    """bmr17210 — DnaK NBD + ATP + AGS + MG. Only MG is a metal."""
    out = comp.detect_bound(load_entry(17210))
    assert out["has_metal"] is True
    assert out["metal_comp_ids"] == "MG"
    assert out["ligand_comp_ids"] == "AGS;ATP;MG"
    assert "ATP" in out["ligand_names"]


@requires_bmrb_data
@pytest.mark.parametrize("entry_id", [25640, 34125, 34240])
def test_water_only_extra_entity_is_not_a_bound_complex(entry_id):
    """bmr25640 (cytochrome c, 105 aa), bmr34125 (cytotoxin-1, 60 aa),
    bmr34240 (engrailed homeodomain, 64 aa): protein-only depositions that were
    discarded from every tier solely because a WATER entity is listed."""
    out = comp.detect_bound(load_entry(entry_id))
    assert out["has_water"] is True
    assert out["multi_protein_assembly"] is False
    assert out["is_bound"] is False
    # the WATER record still shows up in the raw, uninterpreted row count
    assert out["n_entity_assembly_rows"] == 2


@requires_bmrb_data
@pytest.mark.parametrize(("entry_id", "comp_id"), [(6123, "CTO"), (7114, "BCD")])
def test_saccharide_typed_ligands_are_labelled(entry_id, comp_id):
    """bmr6123 (D-SACCHARIDE CTO) / bmr7114 (SACCHARIDE BCD) match neither
    ``polymer`` nor ``non-polymer``. They are still ``is_bound`` via the
    assembly branch, but were invisible to every ligand label."""
    out = comp.detect_bound(load_entry(entry_id))
    assert out["has_non_polymer"] is False
    assert out["has_other_ligand"] is True
    assert out["ligand_comp_ids"] == comp_id
    assert out["is_bound"] is True


@requires_bmrb_data
def test_untyped_entity_with_a_comp_label_is_a_ligand():
    """bmr16669 — RhoA + GTPgS, ``_Entity.Type = '.'`` and the only ligand
    evidence is ``_Entity.Nonpolymer_comp_label = $chem_comp_GTPgS``."""
    out = comp.detect_bound(load_entry(16669))
    assert out["has_other_ligand"] is True
    assert out["ligand_comp_ids"] == "GTPgS"


@requires_bmrb_data
def test_metal_never_makes_an_entry_bound_on_its_own():
    """Labelling-only claim: reviving ``has_metal`` must not move any entry into
    ``is_bound`` that was not already there via ``has_non_polymer``."""
    for entry_id in (6191, 16307, 17210):
        out = comp.detect_bound(load_entry(entry_id))
        assert out["has_metal"] is True
        assert out["has_non_polymer"] is True


# --------------------------------------------------------------------------- #
# terminal caps (ACE, NH2) belong to the chain, they are no partner
# --------------------------------------------------------------------------- #


def _non_polymer(eid, comp_id, name):
    return SimpleNamespace(
        id=eid,
        name=name,
        type="non-polymer",
        polymer_type="",
        nonpolymer_comp_id=comp_id,
        nonpolymer_comp_label=f"$chem_comp_{comp_id}",
    )


def _member(rid, eid):
    return EntityAssemblyRow(
        str(rid), f"m{rid}", eid, f"$e{eid}", "native", "no", "", ""
    )


@pytest.mark.parametrize("cap", ["ACE", "NH2"])
def test_a_terminal_cap_alone_does_not_make_an_entry_bound(cap):
    """A cap deposited as its own non-polymer entity, here also an assembly
    member, is part of the chain: no non-polymer partner, no second member."""
    entry = stub_entry(assembly_rows=[_member(1, "1"), _member(2, "2")])
    entry.entities["2"] = _non_polymer("2", cap, "cap")
    out = comp.detect_bound(entry)
    assert out["is_bound"] is False
    assert out["has_non_polymer"] is False
    assert out["multi_protein_assembly"] is False
    assert out["ligand_comp_ids"] == ""
    assert out["ligand_names"] == ""


def test_a_cap_beside_a_ligand_leaves_the_entry_bound():
    entry = stub_entry()
    entry.entities["2"] = _non_polymer("2", "ACE", "ACETYL GROUP")
    entry.entities["3"] = _non_polymer("3", "ATP", "ATP")
    out = comp.detect_bound(entry)
    assert out["is_bound"] is True
    assert out["has_non_polymer"] is True
    assert out["ligand_comp_ids"] == "ATP"


def test_free_acetate_is_no_cap():
    """ACT (acetate) is a free molecule; only ACE (acetyl group) is a cap."""
    entry = stub_entry()
    entry.entities["2"] = _non_polymer("2", "ACT", "ACETATE ION")
    assert comp.detect_bound(entry)["is_bound"] is True


@requires_bmrb_data
@pytest.mark.parametrize("entry_id", [39, 4842, 6547])
def test_capped_chains_with_no_other_molecule_are_not_bound(entry_id):
    """bmr39 (rat-liver metallothionein-2, N-terminal ACE), bmr4842 (peptide YY,
    C-terminal NH2), bmr6547 (LAH4, NH2): the cap is the only non-polymer
    entity, so these were bound only through it."""
    out = comp.detect_bound(load_entry(entry_id))
    assert out["is_bound"] is False
    assert out["has_non_polymer"] is False


@requires_bmrb_data
def test_caps_on_a_complex_leave_it_bound():
    """bmr6581 — Hck SH3 domain with the capped PD1 peptide (ACE, NH2)."""
    out = comp.detect_bound(load_entry(6581))
    assert out["multi_protein_assembly"] is True
    assert out["is_bound"] is True


@requires_bmrb_data
def test_reviewed_is_bound_rows_agree_with_the_classifier():
    """docs/dataset/known_issues_reviewed.tsv states each reviewed chain's
    ``is_bound``: bound only through a cap or modified-residue entity, or
    unbound although a partner is known. The classifier must still say so."""
    from trizod import paths
    from trizod.dataset import known_issues as ki
    from trizod.dataset.bound_overrides import load_bound_overrides

    claims = {
        "is_bound_cap_only": True,
        "is_bound_modified_residue_only": True,
        "is_bound_partner_not_listed": False,
    }
    overridden = set(load_bound_overrides())
    wrong = []
    for line in (paths.ROOT / ki.REVIEWED_TSV).read_text().splitlines()[1:]:
        chain, issue = line.split("\t")[:2]
        entry_id = chain.split("_")[0]
        if issue not in claims or entry_id in overridden:
            continue
        if comp.detect_bound(load_entry(entry_id))["is_bound"] is not claims[issue]:
            wrong.append((chain, issue))
    assert wrong == []


# --------------------------------------------------------------------------- #
# PR0 — the build must not swallow classifier errors
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ({"not": "a BmrbEntry"}, "other parsing code"),
        # readable, but without the attributes the classifier reads
        (SimpleNamespace(parser_version=bmrb_parser_version()), "AttributeError"),
    ],
)
def test_build_surfaces_classifier_errors(tmp_path, entry, error):
    """An unusable pickle used to be caught by a bare ``except Exception`` that
    wrote ``{"is_bound": True, "error": ...}`` and let the build complete
    silently with NaN composition metadata on thousands of entries."""
    from trizod.dataset import build

    with (tmp_path / "12345.pkl").open("wb") as fh:
        pickle.dump(entry, fh)

    with pytest.raises(RuntimeError, match=f"12345: .*{error}"):
        build.build_composition_cache(tmp_path)


def test_build_composition_cache_accepts_a_valid_entry(tmp_path):
    from trizod.dataset import build

    entry = stub_entry(assembly_rows=[_row(1, "stub")])
    with (tmp_path / "99999.pkl").open("wb") as fh:
        pickle.dump(entry, fh)

    cache = build.build_composition_cache(tmp_path)
    assert cache["99999"]["is_bound"] is False
    assert cache["99999"]["n_copies"] == 1


def test_non_unique_entity_ids_are_an_error():
    """Two entity records with one ID would count as two entities: a real
    exception, not an assert that ``python -O`` strips."""
    entry = stub_entry()
    entry.entities["1b"] = entry.entities["1"]
    with pytest.raises(ValueError, match="non-unique entity IDs"):
        comp.detect_bound(entry)


def test_exclude_homo_oligomers_flag_is_opt_in():
    """Decision D3: oligomeric state is annotated everywhere, never filtered by
    default. The opt-in flag must exist and must default to off."""
    from trizod.dataset import build

    parser = build.make_parser()
    assert parser.parse_args([]).exclude_homo_oligomers is False
    assert parser.parse_args(["--exclude-homo-oligomers"]).exclude_homo_oligomers


def test_the_build_lists_unbound_entries_that_declare_a_partner():
    from trizod.dataset import build

    none = {
        "declared_organic_ligands": 0,
        "declared_metal_ions": 0,
        "assembly_rows_without_entity": 0,
    }
    comp_by_entry = {"50676": {"is_bound": False}, "7": {"is_bound": True}}
    comp_by_entry["12"] = {"is_bound": False}
    partners = {
        "50676": {**none, "declared_organic_ligands": 1},
        "7": {**none, "declared_metal_ions": 1},  # bound anyway
        "12": none,
    }
    review = build.declared_partner_review(comp_by_entry, partners)
    assert review["entryID"].tolist() == ["50676"]
    assert review.columns.tolist() == list(build.DECLARED_PARTNER_COLUMNS)
