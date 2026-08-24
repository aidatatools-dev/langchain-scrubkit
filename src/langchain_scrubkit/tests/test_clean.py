"""The shape-safety layer, tested without building an agent.

These are the tests that matter most: everything the middleware does rests
on the promise that a tool result keeps its type, keeps its format, and
keeps every element it arrived with.
"""
from __future__ import annotations

import json

from langchain_scrubkit._clean import clean_content, clean_text, clean_value

OPTS: dict = {
    "placeholder_policy": "flag",
    "drop_exact_duplicates": False,
    "coerce_numeric_text": False,
    "repair_keys": False,
    "trim_whitespace": True,
    "detect_duplicates": False,
}


# -- a string in gives a string out ---------------------------------------

def test_plain_text_is_cleaned_and_stays_a_string():
    out, _ = clean_text("CafÃ© <b>Noir</b>&nbsp;", OPTS)
    assert out == "Café Noir"
    assert isinstance(out, str)


def test_a_json_document_stays_a_json_document():
    """scrubkit handed this string directly would return a list. The tool
    result's content is typed `str`; it has to come back a `str`."""
    src = '[{"title": "CafÃ©", "price": "10"}]'
    out, _ = clean_text(src, OPTS)
    assert isinstance(out, str)
    assert json.loads(out) == [{"title": "Café", "price": "10"}]


def test_csv_is_not_silently_turned_into_json():
    """The trap this guards: scrubkit recognises CSV and returns parsed
    rows. A tool that returned CSV must not get JSON back."""
    csv = "name,city\nCafÃ© Noir,ZÃ¼rich\nThÃ© Vert,Berlin\nMokka,Wien\n"
    out, _ = clean_text(csv, OPTS)
    assert isinstance(out, str)
    assert out.startswith("name,city")
    assert "Café Noir" in out and "Zürich" in out
    assert "[" not in out and "{" not in out


def test_text_that_merely_looks_like_json_is_treated_as_text():
    src = "{not really json but starts with a brace"
    out, _ = clean_text(src, OPTS)
    assert out == src


# -- nothing to repair means nothing changes ------------------------------

def test_clean_text_is_byte_identical_when_there_is_nothing_to_fix():
    for src in ("Café Noir", "Plain sentence.", "Via Roma 12\n20121 Milano"):
        out, _ = clean_text(src, OPTS)
        assert out == src


def test_an_already_clean_json_document_keeps_its_exact_formatting():
    """Re-serialising would normalise the whitespace of a document that had
    nothing wrong with it."""
    src = '[\n  {\n    "title": "Café"\n  }\n]'
    out, _ = clean_text(src, OPTS)
    assert out == src


# -- the data-loss path is unreachable ------------------------------------

def test_an_array_of_bare_strings_keeps_every_element():
    """scrubkit 0.1.0 cleans ["a","b"] to []. Wrapping avoids that path."""
    out, _ = clean_value(["CafÃ©", "ThÃ©"], OPTS)
    assert out == ["Café", "Thé"]


def test_an_array_of_numbers_survives():
    out, _ = clean_value([1, 2, 3], OPTS)
    assert out == [1, 2, 3]


def test_a_mixed_array_keeps_its_scalars_in_place():
    out, _ = clean_value([{"t": "CafÃ©"}, "bare text", 42, None], OPTS)
    assert out == [{"t": "Café"}, "bare text", 42, None]


def test_a_json_array_of_strings_survives_through_clean_text():
    out, _ = clean_text('["CafÃ©", "ThÃ©"]', OPTS)
    assert json.loads(out) == ["Café", "Thé"]


def test_nesting_is_walked_to_any_depth():
    out, _ = clean_value({"a": {"b": ["CafÃ©", {"c": "<i>x</i>"}, None, 3.5]}}, OPTS)
    assert out == {"a": {"b": ["Café", {"c": "x"}, None, 3.5]}}


# -- content blocks -------------------------------------------------------

def test_a_text_block_is_cleaned():
    content = [{"type": "text", "text": "CafÃ©"}]
    out, _ = clean_content(content, OPTS)
    assert out == [{"type": "text", "text": "Café"}]


def test_an_image_block_is_never_touched():
    """A text repairer has no business rewriting a base64 payload."""
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
    content = [{"type": "text", "text": "CafÃ©"}, image]
    out, _ = clean_content(content, OPTS)
    assert out[0] == {"type": "text", "text": "Café"}
    assert out[1] is image


def test_bare_strings_inside_a_content_list_are_cleaned():
    out, _ = clean_content(["CafÃ©", "ThÃ©"], OPTS)
    assert out == ["Café", "Thé"]


def test_an_unchanged_content_list_is_returned_as_the_same_object():
    """Identity matters: the middleware skips the copy when nothing moved."""
    content = [{"type": "text", "text": "Café"}]
    out, _ = clean_content(content, OPTS)
    assert out is content


def test_blocks_without_text_are_passed_through():
    content = [{"type": "tool_use", "id": "x"}, {"no_type": True}]
    out, _ = clean_content(content, OPTS)
    assert out is content


def test_non_text_content_is_returned_untouched():
    for value in (None, 42, 3.5, True):
        out, results = clean_content(value, OPTS)
        assert out is value
        assert results == []


# -- the safety frontier is inherited, not reimplemented ------------------

def test_legitimate_values_survive():
    control = [
        {"vendor": "None", "country": "NA", "word": "captcha"},
        {"fa": "می‌تواند", "emoji": "👨‍👩‍👧"},
        {"note": "AT&T: 5 < 7 amps", "size": "3 m², ½ cm"},
    ]
    out, _ = clean_value(control, OPTS)
    assert out == control


def test_a_failed_scrape_is_never_deleted():
    out, result = clean_value([{"desc": "Please wait, verifying you are human"}], OPTS)
    assert out == [{"desc": "Please wait, verifying you are human"}]
    assert any(f["rule"] == "boilerplate.flag" for f in result.flags)


# -- determinism ----------------------------------------------------------

def test_cleaning_is_deterministic_and_idempotent():
    src = '[{"title": "CafÃ© <b>Noir</b>&nbsp;", "stock": "N/A"}]'
    first, _ = clean_text(src, OPTS)
    second, _ = clean_text(src, OPTS)
    assert first == second
    again, _ = clean_text(first, OPTS)
    assert again == first
