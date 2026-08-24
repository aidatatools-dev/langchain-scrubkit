"""The note machinery, unit by unit.

The note lands in the context window of every turn that follows, so its
wording, its length and above all its accuracy are part of the product.
"""
from __future__ import annotations

from langchain_scrubkit._clean import public_path
from langchain_scrubkit._notes import (
    EXTRACTION_FAILURE_RULES,
    ExtractionFailedError,
    append_note,
    collect_flags,
    render_note,
)


class FakeResult:
    """Stands in for a scrubkit CleanResult: only `.flags` is read."""

    def __init__(self, flags):
        self.flags = flags


def flag(rule="boilerplate.flag", path="[0].value", reason="failed"):
    return {"rule": rule, "path": path, "reason": reason}


# -- paths belong to the caller, never to our plumbing --------------------

def test_the_wrapper_is_stripped_from_paths():
    assert public_path("[0].value") == ""
    assert public_path("[0].value[2].title") == "[2].title"
    assert public_path("[0].value.title") == "title"


def test_paths_that_are_not_ours_are_left_alone():
    assert public_path("[3].name") == "[3].name"
    assert public_path("") == ""


def test_collect_flags_publishes_caller_paths():
    flags = collect_flags([FakeResult([flag(path="[0].value[1].desc")])],
                          EXTRACTION_FAILURE_RULES)
    assert flags[0]["path"] == "[1].desc"


# -- only the rules we chose ----------------------------------------------

def test_only_the_named_rules_are_collected():
    results = [FakeResult([
        flag(rule="boilerplate.flag"),
        flag(rule="placeholder.flag_ambiguous"),
        flag(rule="duplicates.flag_near"),
        flag(rule="normalization.flag_nfkc"),
    ])]
    assert len(collect_flags(results, EXTRACTION_FAILURE_RULES)) == 1


def test_the_rule_set_can_be_widened():
    results = [FakeResult([flag(rule="impossible.flag")])]
    assert collect_flags(results, EXTRACTION_FAILURE_RULES) == []
    assert len(collect_flags(results, frozenset({"impossible.flag"}))) == 1


def test_flags_are_gathered_across_every_cleaned_part():
    results = [FakeResult([flag()]), FakeResult([]), FakeResult([flag()])]
    assert len(collect_flags(results, EXTRACTION_FAILURE_RULES)) == 2


# -- wording --------------------------------------------------------------

def test_a_single_flag_with_no_path_reads_as_the_whole_result():
    note = render_note([{"rule": "boilerplate.flag", "path": "", "reason": "x"}])
    assert note.startswith("[scrubkit] This tool result looks like")
    assert " at " not in note


def test_a_single_flag_names_its_location():
    note = render_note([{"rule": "boilerplate.flag", "path": "[2].title", "reason": "x"}])
    assert "at [2].title" in note


def test_several_flags_are_counted_and_listed():
    flags = [{"rule": "boilerplate.flag", "path": f"[{i}].title", "reason": "x"}
             for i in range(3)]
    note = render_note(flags)
    assert "3 values in this tool result look like" in note
    assert "[0].title, [1].title, [2].title" in note


def test_a_long_list_of_paths_is_truncated():
    flags = [{"rule": "boilerplate.flag", "path": f"[{i}].t", "reason": "x"}
             for i in range(9)]
    note = render_note(flags)
    assert "and 4 more" in note
    assert "[8].t" not in note


def test_the_note_always_tells_the_agent_what_to_do():
    note = render_note([{"rule": "boilerplate.flag", "path": "", "reason": "x"}])
    assert "re-run the tool" in note
    assert "rather than treating the text above as data" in note


def test_the_note_quotes_what_triggered_it():
    """Evidence, not assertion: the model has to be able to disagree."""
    note = render_note([{"rule": "boilerplate.flag", "path": "", "reason": "x",
                         "detail": {"phrase_matched": "access denied"}}])
    assert "matched 'access denied'" in note


def test_distinct_triggers_are_all_named_once():
    flags = [
        {"rule": "boilerplate.flag", "path": "[0].t", "reason": "x",
         "detail": {"phrase_matched": "captcha"}},
        {"rule": "boilerplate.flag", "path": "[1].t", "reason": "x",
         "detail": {"phrase_matched": "access denied"}},
        {"rule": "boilerplate.flag", "path": "[2].t", "reason": "x",
         "detail": {"phrase_matched": "captcha"}},
    ]
    note = render_note(flags)
    assert note.count("'captcha'") == 1
    assert "'access denied'" in note


def test_a_flag_without_a_trigger_still_renders():
    note = render_note([{"rule": "boilerplate.flag", "path": "", "reason": "x"}])
    assert "matched" not in note


def test_the_note_never_leaks_the_internal_wrapper():
    """Regression guard: an early version wrote '[0].value' into the note
    the model reads."""
    flags = collect_flags([FakeResult([flag(path="[0].value[1].desc"), flag()])],
                          EXTRACTION_FAILURE_RULES)
    note = render_note(flags)
    assert "[0].value" not in note
    assert "[1].desc" in note


# -- where the note goes --------------------------------------------------

def test_a_note_is_appended_to_string_content():
    assert append_note("page text", "NOTE") == "page text\n\nNOTE"


def test_empty_content_becomes_just_the_note():
    assert append_note("", "NOTE") == "NOTE"


def test_a_note_becomes_a_text_block_in_block_content():
    out = append_note([{"type": "text", "text": "a"}], "NOTE")
    assert out[-1] == {"type": "text", "text": "NOTE"}
    assert len(out) == 2


def test_content_with_nowhere_to_put_a_note_is_untouched():
    for value in (None, 42, True):
        assert append_note(value, "NOTE") is value


# -- the exception --------------------------------------------------------

def test_the_error_names_the_locations_when_it_has_them():
    err = ExtractionFailedError(["[0].t", "[1].t"], "bot wall")
    assert "at [0].t, [1].t" in str(err)
    assert err.paths == ["[0].t", "[1].t"]


def test_the_error_reads_cleanly_with_no_location():
    err = ExtractionFailedError([""], "bot wall")
    assert " at " not in str(err)
    assert str(err).endswith("bot wall")
    assert err.paths == []
