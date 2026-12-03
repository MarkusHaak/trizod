"""Helpers shared by the manuscript figure and number scripts.

``chezod`` loads CheZOD and TriZOD Z-scores and compares them per entry
(used by ``scripts/figures/paper`` and ``scripts/validation``). It needs no
matplotlib; the figure scripts under ``scripts/figures/paper`` do:

    from trizod.figures.chezod import load_chezod, load_trizod, summarize
"""
