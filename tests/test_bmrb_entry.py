"""Entry-level parsing regressions for BmrbEntry, on synthetic NMR-STAR files
and (where the BMRB mirror is present) real entries."""

import math
import os
import subprocess
import sys

import pytest

from tests.conftest import BMRB_DIR, requires_bmrb_data
from trizod.bmrb import bmrb

# --------------------------------------------------------------------------- #
# a synthetic entry, assembled from saveframes
# --------------------------------------------------------------------------- #

HEAD = """\
data_99999

save_entry_information
   _Entry.Sf_category                 entry_information
   _Entry.Sf_framecode                entry_information
   _Entry.ID                          99999
   _Entry.Title                       'a peptide'
   _Entry.Details                     .
   _Entry.Experimental_method         NMR
   _Entry.Experimental_method_subtype solution
save_
"""

CITATION = """
save_citation_{id}
   _Citation.Sf_category      citations
   _Citation.Sf_framecode     citation_{id}
   _Citation.ID               {id}
   _Citation.Class            '{cls}'
   _Citation.Title            '{title}'
   _Citation.DOI              {doi}
   _Citation.Journal_abbrev   'J. Test'

   loop_
      _Citation_keyword.Keyword
      _Citation_keyword.Citation_ID

      '{keyword}'   {id}
   stop_
save_
"""

MOLECULE = """
save_assembly
   _Assembly.Sf_category   assembly
   _Assembly.Sf_framecode  assembly
   _Assembly.ID            1
   _Assembly.Name          peptide

   loop_
      _Entity_assembly.ID
      _Entity_assembly.Entity_assembly_name
      _Entity_assembly.Entity_ID
      _Entity_assembly.Entity_label
      _Entity_assembly.Physical_state
      _Entity_assembly.Assembly_ID

      1   peptide   1   $peptide   native   1
   stop_
save_

save_peptide
   _Entity.Sf_category                    entity
   _Entity.Sf_framecode                   peptide
   _Entity.ID                             1
   _Entity.Name                           peptide
   _Entity.Type                           polymer
   _Entity.Polymer_type                   polypeptide(L)
   _Entity.Polymer_seq_one_letter_code    AGAGA
save_
"""

SAMPLE = """
save_sample_1
   _Sample.Sf_category    sample
   _Sample.Sf_framecode   sample_1
   _Sample.ID             1
   _Sample.Type           solution

   loop_
      _Sample_component.ID
      _Sample_component.Mol_common_name
      _Sample_component.Assembly_ID
      _Sample_component.Entity_ID
      _Sample_component.Concentration_val
      _Sample_component.Concentration_val_units
      _Sample_component.Sample_ID

      1   peptide   1   1   1    mM   1
   stop_
save_
"""

CONDITIONS = """
save_sample_conditions_1
   _Sample_condition_list.Sf_category    sample_conditions
   _Sample_condition_list.Sf_framecode   sample_conditions_1
   _Sample_condition_list.ID             1

   loop_
      _Sample_condition_variable.Type
      _Sample_condition_variable.Val
      _Sample_condition_variable.Val_err
      _Sample_condition_variable.Val_units
      _Sample_condition_variable.Sample_condition_list_ID

      temperature   298   .   K   1
      pH            7.0   .   pH  1
   stop_
save_
"""

EXPERIMENT_LIST = """
save_experiment_list
   _Experiment_list.Sf_category    experiment_list
   _Experiment_list.Sf_framecode   experiment_list
   _Experiment_list.ID             1

   loop_
      _Experiment.ID
      _Experiment.Name
      _Experiment.Raw_data_flag
      _Experiment.Sample_ID
      _Experiment.Sample_label
      _Experiment.Sample_state
      _Experiment.Sample_condition_list_ID
      _Experiment.Sample_condition_list_label
      _Experiment.Mass_spectrometer_ID
      _Experiment.Mass_spectrometer_label
      _Experiment.Experiment_list_ID

      1   '2D 1H-15N HSQC'   no   1   $sample_1   isotropic   1   $cond_1   .   .   1
   stop_
save_
"""

SHIFTS = """
save_assigned_chem_shifts
   _Assigned_chem_shift_list.Sf_category                 assigned_chemical_shifts
   _Assigned_chem_shift_list.Sf_framecode                assigned_chem_shifts
   _Assigned_chem_shift_list.ID                          1
   _Assigned_chem_shift_list.Sample_condition_list_ID    1

   loop_
      _Chem_shift_experiment.Experiment_ID
      _Chem_shift_experiment.Experiment_name
      _Chem_shift_experiment.Sample_ID
      _Chem_shift_experiment.Sample_state
      _Chem_shift_experiment.Assigned_chem_shift_list_ID

      {experiment_id}   '2D 1H-15N HSQC'   {sample_id}   isotropic   1
   stop_

   loop_
      _Atom_chem_shift.ID
      _Atom_chem_shift.Entity_assembly_ID
      _Atom_chem_shift.Entity_ID
      _Atom_chem_shift.Seq_ID
      _Atom_chem_shift.Comp_ID
      _Atom_chem_shift.Atom_ID
      _Atom_chem_shift.Atom_type
      _Atom_chem_shift.Val
      _Atom_chem_shift.Val_err
      _Atom_chem_shift.Ambiguity_code
      _Atom_chem_shift.Assigned_chem_shift_list_ID

      1   1   1   2   GLY   N   N   109.0   .   1   1
      2   1   1   2   GLY   H   H   8.30    .   1   1
   stop_
save_
"""


def _citation(id_, cls, title, doi=".", keyword="kw"):
    return CITATION.format(id=id_, cls=cls, title=title, doi=doi, keyword=keyword)


def _entry(
    tmp_path,
    citations=(),
    samples=True,
    experiment_list=True,
    experiment_id="1",
    sample_id="1",
):
    text = HEAD + "".join(citations) + MOLECULE
    text += SAMPLE if samples else ""
    text += CONDITIONS
    text += EXPERIMENT_LIST if experiment_list else ""
    text += SHIFTS.format(experiment_id=experiment_id, sample_id=sample_id)
    entry_dir = tmp_path / "bmr99999"
    entry_dir.mkdir()
    (entry_dir / "bmr99999_3.str").write_text(text)
    return bmrb.BmrbEntry("99999", entry_dir)


def test_synthetic_entry_parses(tmp_path):
    entry = _entry(tmp_path)
    assert list(entry.get_peptide_shifts()) == [("1", "1", "1")]
    assert entry.citation_title is None


# --------------------------------------------------------------------------- #
# the citation: the entry citation, not the first in file order
# --------------------------------------------------------------------------- #


def test_entry_citation_wins_over_an_earlier_reference_citation(tmp_path):
    # bmr15437 lists a 'reference citation' (the library paper) first.
    entry = _entry(
        tmp_path,
        citations=[
            _citation("1", "reference citation", "an earlier paper", keyword="old"),
            _citation("2", "entry citation", "this assignment", "10.1/x", "new"),
        ],
    )
    assert entry.citation_title == "this assignment"
    assert entry.citation_DOI == "10.1/x"
    assert entry.citation_journal == "J. Test"
    assert entry.citation_keywords == ["new"]


def test_without_an_entry_citation_the_first_citation_is_read(tmp_path):
    entry = _entry(
        tmp_path,
        citations=[
            _citation("1", "reference citation", "first paper"),
            _citation("2", "reference citation", "second paper"),
        ],
    )
    assert entry.citation_title == "first paper"


# --------------------------------------------------------------------------- #
# optional saveframes
# --------------------------------------------------------------------------- #


def test_entry_without_experiment_list_keeps_its_shifts(tmp_path):
    # 27 entries of the 2026-11-11 snapshot hold no experiment list (bmr6588,
    # 6985, ...); the shift table names its sample directly.
    entry = _entry(tmp_path, experiment_list=False)
    assert entry.experiment_list.experiments == []
    shifts = entry.get_peptide_shifts()
    assert list(shifts) == [("1", "1", "1")]
    assert shifts[("1", "1", "1")][3] == ["1"]


def test_without_experiment_list_a_cited_experiment_is_no_rejection(tmp_path):
    # bmr6502/6588/6985/10062 cite an Experiment_ID although no list exists.
    entry = _entry(tmp_path, experiment_list=False, experiment_id="3")
    shifts = entry.get_peptide_shifts()
    assert shifts[("1", "1", "1")][3] == ["1"]


def test_a_missing_experiment_still_rejects_the_table_when_a_list_exists(tmp_path):
    entry = _entry(tmp_path, experiment_id="3")
    assert entry.get_peptide_shifts() == {}


def test_entry_without_sample_saveframe_has_no_samples(tmp_path):
    entry = _entry(tmp_path, samples=False, experiment_list=False, sample_id=".")
    assert entry.samples == {}
    shifts = entry.get_peptide_shifts()
    assert shifts[("1", "1", "1")][3] == []
    assert "samples = []" in str(entry)


def test_entry_without_sample_saveframe_rejects_a_cited_sample(tmp_path):
    entry = _entry(tmp_path, samples=False)
    assert entry.get_peptide_shifts() == {}


# --------------------------------------------------------------------------- #
# the backbone read and the deposited table
# --------------------------------------------------------------------------- #


def _row(atom, val, err="", ambc="1", pos="1", comp="LEU"):
    return ("1", "1", pos, comp, atom, atom[0], val, err, ambc)


@pytest.mark.parametrize("err", ["?", "<0.02", "n/a"])
def test_non_numeric_error_is_unknown_not_fatal(err):
    arr, mask = bmrb.get_valid_bbshifts([_row("CA", "55.1", err)], "L")
    ca = bmrb.BACKBONE_ATOMS.index("CA")
    assert mask[0, ca]
    assert arr[0, ca] == pytest.approx(55.1)


def test_large_error_is_dropped_and_max_err_can_be_switched_off():
    rows = [_row("CA", "55.1", "2.0")]
    ca = bmrb.BACKBONE_ATOMS.index("CA")
    assert not bmrb.get_valid_bbshifts(rows, "L")[1][0, ca]
    assert bmrb.get_valid_bbshifts(rows, "L", max_err=None)[1][0, ca]


@pytest.mark.parametrize("code", ["0", "3", "4", "9"])
def test_ambiguity_filter_drops_other_codes_unless_switched_off(code):
    rows = [_row("CA", "55.1", ambc=code)]
    ca = bmrb.BACKBONE_ATOMS.index("CA")
    assert not bmrb.get_valid_bbshifts(rows, "L")[1][0, ca]
    assert bmrb.get_valid_bbshifts(rows, "L", filter_amb=False)[1][0, ca]


@pytest.mark.parametrize("code", ["1", "2", "", "."])
def test_ambiguity_filter_keeps_codes_one_two_and_none(code):
    rows = [_row("CA", "55.1", ambc=code)]
    assert bmrb.get_valid_bbshifts(rows, "L")[1][0, bmrb.BACKBONE_ATOMS.index("CA")]


def test_deposited_ambiguity_code_zero_is_data_not_null():
    # 209 released backbone rows deposit code 0 (15433_1_1_1: 160 of 933);
    # the scorer drops them, so the table must not show them as "no code".
    rows = [
        _row("HB1", "1.40", ambc="0", comp="ALA"),
        _row("CA", "52.1", ambc=".", comp="ALA"),
        _row("CB", "19.0", ambc="11", comp="ALA"),
    ]
    df = bmrb.get_deposited_shifts(rows, "A")
    codes = dict(zip(df["atom_id"], df["ambiguity_code"]))
    assert codes["HB1"] == 0
    assert codes["CA"] is bmrb.pd.NA
    assert codes["CB"] is bmrb.pd.NA


def test_backbone_and_deposited_reads_share_the_sequence_guards():
    rows = [_row("CA", "55.1", pos="2")]
    assert bmrb.get_valid_bbshifts(rows, "L") is None  # beyond the sequence
    assert bmrb.get_deposited_shifts(rows, "L") is None
    rows = [_row("CA", "55.1", comp="ALA")]  # residue mismatch
    assert bmrb.get_valid_bbshifts(rows, "L") is None
    assert bmrb.get_deposited_shifts(rows, "L") is None
    rows = [_row("CA", "abc")]  # value not a number
    assert bmrb.get_valid_bbshifts(rows, "L") is None
    assert bmrb.get_deposited_shifts(rows, "L") is None
    rows = [_row("CA", "55.1", pos="0")]  # 1-based index
    assert bmrb.get_valid_bbshifts(rows, "L") is None
    assert bmrb.get_deposited_shifts(rows, "L") is None


def test_the_one_based_seq_id_guard_holds_under_python_optimize(tmp_path):
    """The Seq_ID >= 1 guard is no ``assert``: ``python -O`` strips asserts,
    which let Seq_ID 0 through to read the residue from the sequence's end."""
    code = (
        "from trizod.bmrb import bmrb\n"
        "rows = [('1', '1', '0', 'LEU', 'CA', 'C', '55.1', '', '1')]\n"
        "print(bmrb.get_valid_bbshifts(rows, 'L') is None,"
        " bmrb.get_deposited_shifts(rows, 'L') is None)\n"
    )
    out = subprocess.run(
        [sys.executable, "-O", "-c", code],
        cwd=tmp_path,
        env={**os.environ, "PYTHONHASHSEED": "0"},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["True", "True"]


def test_backbone_read_ignores_non_canonical_residues():
    rows = [_row("CA", "55.1"), ("1", "1", "2", "SEP", "CA", "C", "56.0", ".", "1")]
    arr, mask = bmrb.get_valid_bbshifts(rows, "LX")
    assert mask.sum() == 1
    assert not math.isnan(arr[0, bmrb.BACKBONE_ATOMS.index("CA")])


# --------------------------------------------------------------------------- #
# real entries
# --------------------------------------------------------------------------- #


@requires_bmrb_data
def test_entry_details_uses_details_tag_not_title():
    """Regression for #12: BmrbEntry.details must be sourced from _Entry.Details,
    not _Entry.Title. Otherwise the entry-level details text is never scanned by
    the keyword blacklist (denatur/unfold/misfold/interacti/bound).

    bmr26999 has:
      _Entry.Title   = "Adenylate kinase in Apo form"
      _Entry.Details = "Adenylate kinase in Apo form plus bound to Ap5A, ATP, and AMP"
    so 'bound' appears only in the Details tag.
    """
    entry_dir = BMRB_DIR / "bmr26999"
    if not entry_dir.exists():
        pytest.skip("BMRB 26999 not available in BMRB_DIR")

    entry = bmrb.BmrbEntry("26999", entry_dir)

    assert entry.details is not None
    # 'bound' is present in _Entry.Details but not in _Entry.Title.
    assert "bound" in entry.details.lower()
    assert entry.details.strip() != entry.title.strip()


@requires_bmrb_data
def test_real_entry_citation_class():
    entry_dir = BMRB_DIR / "bmr15437"
    if not entry_dir.exists():
        pytest.skip("BMRB 15437 not available in BMRB_DIR")
    entry = bmrb.BmrbEntry("15437", entry_dir)
    assert entry.citation_title.startswith("NMR assignment of S836")
