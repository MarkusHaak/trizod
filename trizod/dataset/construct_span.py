"""Labelled residues outside the SIFTS UniProt span, per chain (release
validation 2026-11-17c, G43).

A construct carries residues its UniProt entry does not: tags, linkers, a
fusion partner. The construct-caveat class ``outside_uniprot_span_sifts`` lists
the chains that hold any; its CHANGELOG share must be residue-level (the
labelled residues outside the span over the labelled residues assessed), not
the scored residues of the chains listed (22.8 % in the round-3 deposit against
a residue-level 2.1 %). This module measures it the way the validation's
verifier did, from the release Parquet and the dated cross-reference sources
(``trizod.bmrb.xref_sources``: wwPDB SEQRES and SIFTS):

* a chain is assessed when its ``uniprot_source`` is ``sifts`` and one of its
  ``xrefs`` is a SIFTS UniProt link (``details`` "<pdb> chain <id>") to an
  accession in its ``uniprot_ids``;
* its sequence is aligned to the SEQRES of every such PDB chain
  (``trizod.align.local_align``: local Smith-Waterman, BLOSUM62, affine gaps);
  every pair of the alignment counts, identical or substituted, and its ends
  are not trimmed: a residue next to a substitution near a chain end is still
  the construct's residue at that SEQRES position;
* a residue is inside when it is aligned to a SEQRES position within a SIFTS
  segment (``RES_BEG``-``RES_END``) of the accession; one outside the local
  alignment (a tag or linker the SEQRES does not carry) is outside.

:func:`outside_span` returns ``{chain ID: (labelled outside, labelled
assessed)}``.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from trizod import align as al
from trizod.bmrb import xref_sources as xs

_DETAILS = re.compile(r"(\w{4}) chain (\S+)")


def align_map(a: str, b: str) -> np.ndarray:
    """For each position of ``a`` the aligned position of ``b`` (0-based) or -1:
    the pairs of the local alignment (``trizod.align.local_align``)."""
    out = np.full(len(a), -1, dtype=np.int64)
    for i, j in al.local_align(a, b).pairs:
        out[i] = j
    return out


def sifts_links(row: dict) -> list[tuple[tuple[str, str], str]]:
    """``((pdb, chain), accession)`` of the chain's SIFTS UniProt links to its
    own accessions (rows whose ``uniprot_source`` is ``sifts``)."""
    if row.get("uniprot_source") != "sifts":
        return []
    accs = set(row.get("uniprot_ids") or ())
    out = []
    for x in row.get("xrefs") or ():
        if (
            x.get("source") == "sifts"
            and x.get("db") == "UniProt"
            and x.get("accession") in accs
            and x.get("details")
        ):
            m = _DETAILS.match(x["details"])
            if m:
                out.append(((m.group(1).upper(), m.group(2)), x["accession"]))
    return out


def outside_span(rows: list[dict], xref_dir, splits=None) -> dict[str, tuple[int, int]]:
    """``{chain ID: (labelled residues outside the SIFTS UniProt span,
    labelled residues assessed)}`` for every assessed chain of ``splits``
    (default: every split, so every chain a known-issue row may name is
    measured)."""
    xref_dir = Path(xref_dir)
    links = {}
    for r in rows:
        if splits is not None and r["split"] not in splits:
            continue
        lk = sifts_links(r)
        if lk:
            links[r["id"]] = (r, lk)
    if not links:
        return {}
    pdb_ids = {pdb for _, lk in links.values() for (pdb, _), _ in lk}
    seqres = xs.read_seqres(xref_dir / xs.SEQRES, pdb_ids)
    sifts = xs.read_sifts(xref_dir / xs.SIFTS, pdb_ids)
    out = {}
    for cid, (r, lk) in links.items():
        seq = r["sequence"]
        mask = np.asarray([bool(m) for m in r["mask"]], dtype=bool)
        inside = np.zeros(len(seq), dtype=bool)
        assessed = False
        for (pdb, chain), acc in lk:
            sr = seqres.get(pdb, {}).get(chain)
            spans = [
                (seg.res_beg, seg.res_end)
                for seg in sifts.get(pdb, {}).get(chain, ())
                if seg.accession == acc and None not in (seg.res_beg, seg.res_end)
            ]
            if not sr or not spans:
                continue
            assessed = True
            allowed = np.zeros(len(sr), dtype=bool)
            for beg, end in spans:
                allowed[max(0, beg - 1) : min(len(sr), end)] = True
            mp = align_map(seq, sr)
            hit = mp >= 0
            inside[hit] |= allowed[mp[hit]]
        if assessed:
            out[cid] = (int((mask & ~inside).sum()), int(mask.sum()))
    return out
