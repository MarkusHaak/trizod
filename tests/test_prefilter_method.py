"""Experimental-method prefilter, post-filter index alignment and the loss
report (``trizod.pipeline``).

Two defects are pinned here:

* ``""`` in an ``exp-method-whitelist`` is a SENTINEL meaning "accept a missing
  subtype". Joined into the ``str.contains`` alternation it became an empty
  alternative that matches every string, so the tolerant/moderate whitelists were
  dead code and only the ``solid`` blacklist did any work.
* ``postfilter_dataframe`` built its offset-rejection mask with a fresh
  ``RangeIndex`` and OR-ed it against index-aligned columns, so any caller that
  passes a filtered subset silently got a wrong ``pass_post``.

Also pinned: the inclusive non-canonical maximum, keyword and cosolvent flags in
columns of their own, and the text of ``print_filter_losses``, which build logs
are parsed for.
"""

import warnings

import numpy as np
import pytest

from tests._stubs import (
    Entry,
    Sample,
    condition_frame,
    fill,
    post_frame,
    prefilter_tier,
)
from trizod.offsets import off_sigma_col
from trizod.pipeline import flag_column, postfilter_dataframe

METHOD_KEY = ("method (sub-)type", "")

# filter_defaults cells, inlined so this test does not move when the tiers do.
UNFILTERED_WHITELIST, UNFILTERED_BLACKLIST = ["", "."], []
TOLERANT_WHITELIST, TOLERANT_BLACKLIST = ["", "solution", "structure"], ["solid"]
STRICT_WHITELIST, STRICT_BLACKLIST = ["solution", "structure"], ["solid"]


def _method_selection(subtypes, whitelist, blacklist):
    sels_pre = prefilter_tier(
        condition_frame(exp_method_subtype=subtypes),
        "unfiltered",
        item=2,
        method_whitelist=whitelist,
        method_blacklist=blacklist,
        method_fallback="off",
    )
    return [bool(v) for v in sels_pre[METHOD_KEY]]


def test_empty_whitelist_term_is_a_sentinel_not_a_wildcard():
    subtypes = ["X-RAY DIFFRACTION", "solution", None, "SOLID-STATE"]
    assert _method_selection(subtypes, TOLERANT_WHITELIST, TOLERANT_BLACKLIST) == [
        False,  # uninformative subtype: not solution NMR
        True,
        True,  # missing subtype: what the "" sentinel is for
        False,  # blacklisted
    ]


def test_junk_subtypes_rejected_by_the_tolerant_whitelist():
    subtypes = ["THEORETICAL", "STATE", "1H-15N-HSQC", "Magic angle spinning NMR"]
    assert _method_selection(subtypes, TOLERANT_WHITELIST, TOLERANT_BLACKLIST) == [
        False,
        False,
        False,
        False,
    ]


def test_solution_spellings_still_pass():
    subtypes = [
        "solution",
        "SOLUTION",
        "SOLUTION NMR",
        "Solution state",
        "NMR, 20 STRUCTURES",
    ]
    assert all(_method_selection(subtypes, TOLERANT_WHITELIST, TOLERANT_BLACKLIST))


@pytest.mark.parametrize("tier", ["tolerant", "moderate", "strict"])
def test_the_singular_pdb_subtype_passes_every_tier(tier):
    """'NMR, 1 STRUCTURE' is as much solution NMR as 'NMR, 20 STRUCTURES'."""
    subtypes = ["NMR, 1 STRUCTURE", "NMR, 20 STRUCTURES", "X-RAY DIFFRACTION"]
    sels_pre = prefilter_tier(
        condition_frame(exp_method_subtype=subtypes), tier, item=2
    )
    assert list(sels_pre[METHOD_KEY]) == [True, True, False]


def test_strict_whitelist_still_rejects_a_missing_subtype():
    # No "" sentinel in the strict cell, so a null subtype must not pass.
    subtypes = ["X-RAY DIFFRACTION", "solution", None, "SOLID-STATE"]
    assert _method_selection(subtypes, STRICT_WHITELIST, STRICT_BLACKLIST) == [
        False,
        True,
        False,
        False,
    ]


def test_unfiltered_whitelist_still_accepts_everything():
    # The unfiltered cell is ["", "."]: the "." is the real catch-all regex, the
    # "" only adds the missing-subtype class.
    subtypes = ["X-RAY DIFFRACTION", "solution", None, "SOLID-STATE"]
    assert all(_method_selection(subtypes, UNFILTERED_WHITELIST, UNFILTERED_BLACKLIST))


def test_postfilter_uses_the_frame_index_not_positions():
    # A caller may hand postfilter_dataframe a filtered subset, whose index is
    # not a RangeIndex; every row here passes every post-filter criterion.
    subset = post_frame(6).loc[[1, 2, 3, 5]].copy()
    postfilter_dataframe(subset, 1, 1, 0.0, False, ["zscores"])
    assert subset["pass_post"].tolist() == [True, True, True, True]


def test_postfilter_still_rejects_large_offsets_in_a_subset():
    df = post_frame(6)
    df.loc[3, off_sigma_col("CA")] = np.nan  # offset rejected during scoring
    subset = df.loc[[1, 2, 3, 5]].copy()
    postfilter_dataframe(subset, 1, 1, 0.0, False, ["zscores"])
    assert subset["pass_post"].tolist() == [True, True, False, True]


# --------------------------------------------------------------------------- #
# the non-canonical fraction is inclusive at its maximum
# --------------------------------------------------------------------------- #


def test_noncanonical_fraction_equal_to_the_maximum_passes():
    """1 in 40 is 0.025, moderate's inclusive maximum, also in floating point."""
    seqs = ["A" * (40 * k - k) + "U" * k for k in (1, 3, 9)] + ["A" * 38 + "UU"]
    sels_pre = prefilter_tier(condition_frame(seq=seqs), "moderate", item=2)
    assert list(sels_pre[("non-canonical frac", "[0, 0.025]")]) == [
        True,
        True,
        True,
        False,
    ]


# --------------------------------------------------------------------------- #
# a keyword or cosolvent is a filter of its own, whatever its spelling
# --------------------------------------------------------------------------- #


def test_a_keyword_spelled_like_a_column_or_filter_replaces_nothing():
    """The flags live in their own columns (``keyword:<kw>``,
    ``cosolvent:<token>``) and criteria (``("keyword", kw)``), so a keyword
    named like a column, a filter or a cosolvent token filters on its own."""
    names = ["pH", "pressure", "paramagnetic", "missing values", "urea"]
    df = condition_frame(pH=[7.0, 7.0])
    for name in names:
        df[flag_column("keyword", name)] = [False, True]
    df[flag_column("cosolvent", "urea")] = [False, False]
    out, _, sels_pre, sels_kws, sels_cos, sels_para, sels_all = prefilter_tier(
        df,
        "tolerant",
        item=None,
        keywords=names,
        perturbing_cosolvents=["urea"],
        exclude_paramagnetic=True,
    )
    assert out["pass_pre"].tolist() == [True, False]
    assert out["pH"].tolist() == [7.0, 7.0]
    assert list(sels_kws) == names and list(sels_cos) == ["urea"]
    assert len(sels_all) == 1 + len(sels_pre) + len(names) + 1 + len(sels_para)


@pytest.mark.parametrize("tier", ["unfiltered", "tolerant", "moderate", "strict"])
def test_the_shipped_lists_are_accepted(tier):
    from trizod.trizod import filter_defaults

    keywords = list(filter_defaults.loc[tier, "keywords-blacklist"])
    cosolvents = list(filter_defaults.loc[tier, "perturbing-cosolvents"])
    df = condition_frame()
    for name in keywords:
        df[flag_column("keyword", name)] = False
    for name in cosolvents:
        df[flag_column("cosolvent", name)] = False
    out = prefilter_tier(
        df, tier, item=0, keywords=keywords, perturbing_cosolvents=cosolvents
    )
    assert out["pass_pre"].all()


def test_fill_row_data_writes_the_flags_in_their_own_columns():
    row = fill(Entry({"1": Sample()}), ["urea"], ["denatur", "pH"])
    assert {"cosolvent:urea", "keyword:denatur", "keyword:pH"} <= set(row.index)
    assert "urea" not in row.index and "denatur" not in row.index
    assert row["pH"] == 7.0  # the condition, not the keyword's flag


def test_loss_report_takes_a_one_letter_keyword(capsys):
    """The report used to index key[1] of the bare keyword names."""
    from trizod.pipeline import print_filter_losses

    df = condition_frame()
    df[flag_column("keyword", "x")] = [True]
    pre = prefilter_tier(df, "tolerant", item=None, keywords=["x"])
    for column, value in post_frame(1).items():
        if column not in df:
            df[column] = value
    post = postfilter_dataframe(df, 1, 1, 0.0, False, ["zscores"])
    print_filter_losses(df, *pre[1:], *post)
    report = capsys.readouterr().out
    assert ".*x.*" in report
    assert "final dataset entries" in report


# --------------------------------------------------------------------------- #
# the loss report counts the missing-value gate
# --------------------------------------------------------------------------- #


def _pre_report_rows(report):
    """``{criterion: (filtered, unique)}`` of the pre-computation block."""
    block = report.split("Pre-computation filtering results")[1]
    block = block.split("total filtered")[0]
    rows = {}
    for line in block.splitlines():
        name, sep, counts = line.rpartition(" : ")
        values = counts.split()
        if sep and len(values) == 2 and all(v.isdigit() for v in values):
            rows[" ".join(name.split()[:2])] = tuple(int(v) for v in values)
    return rows


def test_loss_report_counts_rows_with_a_missing_value(capsys):
    """'unique' means: the row passes once that one criterion is dropped. A row
    that also lacks a required value never passes, and a criterion that cannot
    be evaluated (no method) rejects the row."""
    from trizod.pipeline import print_filter_losses

    df = condition_frame(
        ionic_strength=[0.1, np.nan, 0.1, 0.1, 10.0],
        exp_method=["NMR", "NMR", None, "NMR", "NMR"],
        total_bbshifts=[200, 200, 200, np.nan, 200],
    )
    pre = prefilter_tier(df, "strict", item=None)
    assert df["pass_pre"].tolist() == [True, False, False, False, False]
    for column, value in post_frame(len(df)).items():
        if column not in df:
            df[column] = value
    post = postfilter_dataframe(df, 1, 1, 0.0, False, ["zscores"])
    print_filter_losses(df, *pre[1:], *post)
    rows = _pre_report_rows(capsys.readouterr().out)
    assert rows["missing values"] == (3, 1)  # only the row without bb shifts
    assert rows["ionic strength"] == (2, 1)  # the NaN row lacks a value too
    assert rows["method (sub-)type"] == (1, 0)


# --------------------------------------------------------------------------- #
# the loss report's layout is an interface: build logs are parsed by
# scripts/manuscript/make_numbers.py and scripts/figures/paper/supp_s3_filter_losses.py
# --------------------------------------------------------------------------- #


def _loss_report(capsys, ionic_strength, keyword, cosolvent, paramagnetic, ca_offset):
    """The report of a strict run over ``condition_frame`` rows with these
    per-row values, keyword ``denatur`` and cosolvent ``urea``."""
    from trizod.pipeline import print_filter_losses

    df = condition_frame(ionic_strength=ionic_strength, paramagnetic=paramagnetic)
    df[flag_column("keyword", "denatur")] = keyword
    df[flag_column("cosolvent", "urea")] = cosolvent
    pre = prefilter_tier(
        df,
        "strict",
        item=None,
        keywords=["denatur"],
        perturbing_cosolvents=["urea"],
        exclude_paramagnetic=True,
    )
    for column, value in post_frame(len(df)).items():
        if column not in df:
            df[column] = value
    df[off_sigma_col("CA")] = ca_offset
    post = postfilter_dataframe(df, 1, 1, 0.0, False, ["zscores"])
    print_filter_losses(df, *pre[1:], *post)
    return capsys.readouterr().out


#: The report of :func:`test_loss_report_layout_is_pinned`, line by line.
#: Trailing blanks are part of the layout (the header columns are padded).
PINNED_LOSS_REPORT = (
    "",
    "Pre-computation filtering results",
    "=" * 75,
    "                               criterium : filtered   unique    ",
    "missing values                           :          0          0",
    "method (sub-)type                        :          0          0",
    "temperature               [273.0, 313.0] :          0          0",
    "ionic strength                [0.0, 0.5] :          1          1",
    "pH                            [6.0, 8.0] :          0          0",
    "peptide length                 [15, inf] :          0          0",
    "bb shift types                  [4, inf] :          0          0",
    "bb shift positions             [12, inf] :          0          0",
    "bb shift fraction             [0.8, inf] :          0          0",
    "non-canonical frac              [0, 0.0] :          0          0",
    "X fraction                      [0, 0.0] :          0          0",
    "pressure                    [0, 400) bar :          0          0",
    "membrane mimetic                         :          0          0",
    "",
    "                                 keyword : filtered   unique    ",
    ".*denatur.*                              :          1          1",
    "",
    "                    perturbing cosolvent : filtered   unique    ",
    ".*urea.*                                 :          1          0",
    "",
    "paramagnetic                             :          1          0",
    "-" * 75,
    "total filtered                           :          3 of       5 ( 60.00 %)",
    "=" * 75,
    "",
    "remaining for scores computation         :          2 of       5 ( 40.00 %)",
    "",
    "",
    "Rejected offsets stats",
    "=" * 75,
    "                backbone atom identifier : rejected   unique    ",
    "C                                        :          0          0",
    "CA                                       :          1          1",
    "CB                                       :          0          0",
    "HA                                       :          0          0",
    "H                                        :          0          0",
    "N                                        :          0          0",
    "HB                                       :          0          0",
    "=" * 75,
    "",
    "",
    "Post-computation filtering results",
    "=" * 75,
    "                               criterium : filtered   unique    ",
    "bb shift types                  [1, inf] :          0          0",
    "bb shift positions              [1, inf] :          0          0",
    "bb shift fraction             [0.0, inf] :          0          0",
    "error in computation                     :          0          0",
    "rejected due to any offset               :          1          1",
    "-" * 75,
    "total filtered                           :          1 of       2 ( 50.00 %)",
    "=" * 75,
    "",
    "final dataset entries                    :          1 of       5 ( 20.00 %)",
)


def test_loss_report_layout_is_pinned(capsys):
    """Every block, row and total of the report, byte for byte. Row 1 fails the
    ionic strength, row 2 the keyword, row 3 the cosolvent and the paramagnetic
    flag, and row 4 has its CA offset rejected after scoring."""
    report = _loss_report(
        capsys,
        ionic_strength=[0.1, 1.0, 0.1, 0.1, 0.1],
        keyword=[False, False, True, False, False],
        cosolvent=[False, False, False, True, False],
        paramagnetic=[False, False, False, True, False],
        ca_offset=[0.0, 0.0, 0.0, 0.0, np.nan],
    )
    assert report.split("\n") == [*PINNED_LOSS_REPORT, ""]


def test_loss_report_with_nothing_scored_prints_nan_without_a_warning(capsys):
    """No row passes the pre-filter: the post-filter share is 0 of 0, which
    prints as ``nan`` and is not a numerical problem worth a RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        report = _loss_report(
            capsys,
            ionic_strength=[1.0, 1.0],
            keyword=[True, False],
            cosolvent=[False, False],
            paramagnetic=[False, False],
            ca_offset=[0.0, 0.0],
        )
    post = report.split("Post-computation filtering results")[1]
    assert (
        "total filtered                           :          0 of       0 (   nan %)"
        in post.splitlines()
    )


@pytest.mark.parametrize("kind", ["keywords", "perturbing_cosolvents"])
def test_an_empty_keyword_or_cosolvent_is_refused(kind):
    """An empty spelling would match every text and drop every chain."""
    import pandas as pd

    from trizod.trizod import create_peptide_dataframe

    lists = {"keywords": ["unfold"], "perturbing_cosolvents": ["urea"]}
    lists[kind] = [lists[kind][0], ""]
    with pytest.raises(ValueError, match="empty"):
        create_peptide_dataframe(pd.DataFrame(), **lists)
