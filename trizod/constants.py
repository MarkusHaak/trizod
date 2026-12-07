"""Constants shared by the parser, the scorer and the dataset code.

``provenance.scoring_cache_version()`` and ``provenance.bmrb_parser_version()``
hash this file, so any edit here, a comment included, misses the ``tmp/wSCS/``
and ``tmp/bmrb_entries/`` caches.
"""

#: The scored backbone atom types. Their order is the column order of every
#: per-residue shift, difference and mask array (shape (n_residues, 7)).
BACKBONE_ATOMS = ["C", "CA", "CB", "HA", "H", "N", "HB"]
# Deprecated pre-2026-04 name, kept for PeptoneBench (trizod_gscores.py imports
# it from here). The same list object, not a copy.
BBATNS = BACKBONE_ATOMS
# Per-atom scale of the secondary chemical shifts (observed - POTENCI
# predicted) in ppm: the role of the sigma values in Eq. 2 of Nielsen & Mulder
# 2016 (doi:10.3389/fmolb.2016.00004). The numbers are the constants of the
# CheZOD program (`refined_weights` in
# https://github.com/protein-nmr/CheZOD/blob/master/chezod1_1.py); how they
# were derived is not documented.
REFINED_WEIGHTS = {
    "C": 0.1846,
    "CA": 0.1982,
    "CB": 0.1544,
    "HA": 0.02631,
    "H": 0.06708,
    "N": 0.4722,
    "HB": 0.02154,
}
#: Three-letter residue code -> one-letter code, the 20 standard amino acids
#: only. ``Entity.seq`` is built with it; any other code becomes X there.
AA3TO1 = {
    "CYS": "C",
    "GLN": "Q",
    "ILE": "I",
    "SER": "S",
    "VAL": "V",
    "MET": "M",
    "ASN": "N",
    "PRO": "P",
    "LYS": "K",
    "THR": "T",
    "PHE": "F",
    "ALA": "A",
    "HIS": "H",
    "GLY": "G",
    "ASP": "D",
    "LEU": "L",
    "ARG": "R",
    "TRP": "W",
    "GLU": "E",
    "TYR": "Y",
}
AA1TO3 = {v: k for k, v in AA3TO1.items()}
#: ``str.translate`` table that turns the 20 standard one-letter codes and X
#: into "#". The non-canonical filter counts the other letters with it; X has
#: a filter of its own.
CANONICAL_AA_MASK = str.maketrans("ARNDCQEGHILKMFPSTYWVX", "#####################")
