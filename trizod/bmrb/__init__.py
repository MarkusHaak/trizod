"""Reading BMRB entries: NMR-STAR parsing (``bmrb``), the membrane-mimetic and
sample-state rules read from it (``membrane``, ``sample_state``), and the
per-chain UniProt and PDB cross-references (``xrefs``, ``xref_sources``,
``uniprot_source``, ``uniprot_map``)."""

from .bmrb import BmrbEntry, get_valid_bbshifts

__all__ = ["BmrbEntry", "get_valid_bbshifts"]
