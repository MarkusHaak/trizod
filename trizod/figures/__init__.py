"""Helpers shared by the manuscript figure and number scripts.

``chezod`` loads CheZOD and TriZOD Z-scores and compares them per entry
(used by ``scripts/figures/paper`` and ``scripts/validation``):

    from trizod.figures.chezod import load_chezod, load_trizod, summarize

``build_entries`` loads a build's parsed entries from its pickle cache and
re-parses those written by other parsing code (Supp. Fig. S3).

Neither needs matplotlib; the figure scripts under ``scripts/figures/paper`` do.
"""
