"""Keyword-blacklist field collection in ``fill_row_data`` (GitHub issue #23).

``_Citation_keyword.Keyword`` and ``_Struct_keywords`` were collected with
``fields.extend(el)`` where ``el`` is a *string*, so the string was exploded into
its characters and no multi-character blacklist keyword could ever match either
field. These tests pin whole-string matching for both.

Which fields are searched at all is deliberately *not* changed here -- the guard
tests below only pin the status quo so the field-scoping change stays a separate,
bisectable diff.
"""

from tests._stubs import Entry, Sample, fill


def _Entry(**kwargs):
    return Entry({"1": Sample(name="sample name")}, **kwargs)


def _fill(entry, keywords):
    return fill(entry, keywords=keywords)


def test_citation_keywords_matched_whole():
    entry = _Entry(citation_keywords=["Protein misfolding"])
    assert _fill(entry, ["misfold"])["keyword:misfold"] is True


def test_struct_keywords_matched_whole():
    entry = _Entry(struct_keywords=["protein-protein interaction"])
    assert _fill(entry, ["interacti"])["keyword:interacti"] is True


def test_scalar_keyword_string_appended_not_exploded():
    # Every corpus entry carries lists today, but the scalar branch must not
    # explode its string either.
    entry = _Entry(citation_keywords="Protein misfolding")
    assert _fill(entry, ["misfold"])["keyword:misfold"] is True
    entry = _Entry(struct_keywords="protein-protein interaction")
    assert _fill(entry, ["interacti"])["keyword:interacti"] is True


def test_single_character_keyword_still_matches():
    # The pre-fix character explosion made 1-character keywords work by accident;
    # whole-string matching must keep them working.
    entry = _Entry(citation_keywords=["Z"], struct_keywords=["E"])
    row = _fill(entry, ["z", "e"])
    assert row["keyword:z"] is True
    assert row["keyword:e"] is True


def test_absent_keyword_stays_false():
    entry = _Entry(citation_keywords=["Protein misfolding"])
    assert _fill(entry, ["denatur"])["keyword:denatur"] is False


def test_none_keyword_fields_are_tolerated():
    entry = _Entry(citation_keywords=None, struct_keywords=None)
    assert _fill(entry, ["misfold"])["keyword:misfold"] is False


def test_sample_descriptive_fields_still_searched():
    # Guard: this change must not alter WHICH fields are searched.
    assert (
        _fill(_Entry(title="Denatured ubiquitin"), ["denatur"])["keyword:denatur"]
        is True
    )
    assert (
        _fill(_Entry(details="in 8 M urea, denatured"), ["denatur"])["keyword:denatur"]
        is True
    )
