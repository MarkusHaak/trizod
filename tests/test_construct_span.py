"""Labelled residues outside the SIFTS UniProt span, residue level (release
validation 2026-11-17c, G43): :mod:`trizod.dataset.construct_span`."""

import gzip

from trizod.bmrb import xref_sources as xs
from trizod.dataset import construct_span as cs


def test_align_map_places_a_tagged_construct_on_its_seqres():
    seqres = "MKTAYIAKQRQISFVKSHFSRQ"
    construct = "GSHM" + seqres[3:]  # a tag in place of the first 3 residues
    mp = cs.align_map(construct, seqres)
    assert list(mp[4:]) == list(range(3, len(seqres)))
    assert all(p < 3 for p in mp[:4])  # the tag aligns (or not) before the span


def test_a_tag_the_seqres_does_not_carry_is_not_aligned():
    # 15740_1_1_1: an expression tag (GAM) in place of the SEQRES's first
    # residues; aligned as substitutions it would land inside the SIFTS span
    core = "EDAVFYFVDDDKICSRDSIIDLIDEYITWRNHVIVFNKD"
    mp = cs.align_map("GAM" + core, "MATKLDY" + core)
    assert list(mp[:3]) == [-1, -1, -1]
    assert list(mp[3:]) == list(range(7, 7 + len(core)))


def test_a_substitution_near_an_end_does_not_unalign_the_residues_beyond_it():
    # insulin B chain variants: the ends are not trimmed
    mp = cs.align_map("GITEQCCTSICSLYQLENYCN", "GIVEQCCTSICSLYQLENYCN")
    assert list(mp) == list(range(21))


def _xref(pdb, chain, acc):
    return {"source": "sifts", "db": "UniProt", "accession": acc,
            "details": f"{pdb} chain {chain}"}  # fmt: skip


def test_outside_span_counts_labelled_residues_outside_the_segment(tmp_path):
    seqres = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
    with gzip.open(tmp_path / xs.SEQRES, "wt") as fh:
        fh.write(f">1abc_A mol:protein length:{len(seqres)}  X\n{seqres}\n")
    with gzip.open(tmp_path / xs.SIFTS, "wt") as fh:
        fh.write("# header\nPDB\tCHAIN\tSP_PRIMARY\tRES_BEG\tRES_END\n")
        fh.write("1abc\tA\tP12345\t6\t33\n")  # the first five SEQRES residues are not
    seq = "GS" + seqres  # two more residues before the SEQRES start
    mask = [True] * len(seq)
    mask[0] = False  # one of the tag residues unlabelled
    rows = [
        {"id": "1_1_1_1", "split": "train", "sequence": seq, "mask": mask,
         "uniprot_source": "sifts", "uniprot_ids": ["P12345"],
         "xrefs": [_xref("1ABC", "A", "P12345")]},
        {"id": "2_1_1_1", "split": "train", "sequence": seq, "mask": mask,
         "uniprot_source": "author", "uniprot_ids": ["P12345"],
         "xrefs": [_xref("1ABC", "A", "P12345")]},  # not a SIFTS-level chain
        {"id": "3_1_1_1", "split": "excluded", "sequence": seq, "mask": mask,
         "uniprot_source": "sifts", "uniprot_ids": ["P12345"],
         "xrefs": [_xref("1ABC", "A", "P12345")]},  # every split is measured
    ]  # fmt: skip
    got = cs.outside_span(rows, tmp_path)
    # labelled: 1 tag residue + 5 SEQRES residues before RES_BEG = 6 outside
    assert got == {"1_1_1_1": (6, len(seq) - 1), "3_1_1_1": (6, len(seq) - 1)}
    assert cs.outside_span(rows, tmp_path, splits=("train",)) == {
        "1_1_1_1": (6, len(seq) - 1)
    }
