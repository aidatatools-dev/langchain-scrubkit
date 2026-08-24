"""`scrub()` in a chain: shape in, same shape out, repaired."""
from __future__ import annotations

import asyncio
import json

import pytest
from langchain_core.runnables import RunnableLambda

from langchain_scrubkit import ExtractionFailedError, scrub

CAPTCHA = "Please wait, verifying you are human"


# -- it is a Runnable, and it composes ------------------------------------

def test_it_composes_with_the_pipe_operator():
    scraper = RunnableLambda(lambda _: "CafÃ© <b>Noir</b>&nbsp;")
    chain = scraper | scrub()
    assert chain.invoke(None) == "Café Noir"


def test_it_names_itself_in_a_trace():
    assert scrub().name == "scrub"


def test_it_works_on_the_async_path():
    """RunnableLambda runs a sync callable in a thread for ainvoke, so the
    async path is real even though the cleaning itself is synchronous."""
    assert asyncio.run(scrub().ainvoke("CafÃ©")) == "Café"


def test_batch_works():
    assert scrub().batch(["CafÃ©", "ThÃ©"]) == ["Café", "Thé"]


# -- shape is preserved ---------------------------------------------------

def test_a_string_stays_a_string():
    out = scrub().invoke("CafÃ© <b>Noir</b>&nbsp;")
    assert out == "Café Noir"


def test_a_row_is_cleaned_as_data_not_passed_through():
    """The difference from the middleware: here a dict is the scraped
    record, not a content block."""
    assert scrub().invoke({"title": "CafÃ©"}) == {"title": "Café"}


def test_a_list_of_rows_keeps_every_element():
    rows = [{"t": "CafÃ©"}, "bare", 42, None]
    assert scrub().invoke(rows) == [{"t": "Café"}, "bare", 42, None]


def test_a_json_string_stays_a_json_string():
    out = scrub().invoke('[{"t": "CafÃ©"}]')
    assert isinstance(out, str)
    assert json.loads(out) == [{"t": "Café"}]


def test_csv_is_not_turned_into_json():
    csv = "name,city\nCafÃ© Noir,ZÃ¼rich\nThÃ© Vert,Berlin\nMokka,Wien\n"
    out = scrub().invoke(csv)
    assert out.startswith("name,city")


def test_nothing_to_repair_means_nothing_changes():
    for value in ("Café Noir", {"t": "Café"}, [1, 2, 3]):
        assert scrub().invoke(value) == value


def test_the_safety_frontier_is_the_same_one():
    control = {"vendor": "None", "country": "NA", "fa": "می‌تواند"}
    assert scrub().invoke(control) == control


# -- options --------------------------------------------------------------

def test_scrubkit_options_are_honoured():
    rows = [{"stock": "N/A"}]
    assert scrub().invoke(rows) == rows
    assert scrub(placeholder_policy="null_all").invoke(rows) == [{"stock": None}]


def test_an_invalid_option_is_rejected_when_the_runnable_is_built():
    with pytest.raises(ValueError, match="placeholder_policy"):
        scrub(placeholder_policy="nope")


def test_an_invalid_mode_is_rejected_when_the_runnable_is_built():
    with pytest.raises(ValueError, match="on_flags"):
        scrub(on_flags="shout")


# -- flags ----------------------------------------------------------------

def test_silence_is_the_default_in_a_chain():
    assert scrub().invoke(CAPTCHA) == CAPTCHA


def test_raise_stops_the_pipeline():
    """The useful one here: do not write a captcha page into a vector
    store."""
    with pytest.raises(ExtractionFailedError):
        scrub(on_flags="raise").invoke(CAPTCHA)


def test_raise_stays_quiet_on_healthy_content():
    assert scrub(on_flags="raise").invoke("CafÃ©") == "Café"


def test_note_annotates_text():
    out = scrub(on_flags="note").invoke(CAPTCHA)
    assert out.startswith(CAPTCHA)
    assert "[scrubkit]" in out


def test_note_has_nowhere_to_go_on_a_row_and_says_so_by_doing_nothing():
    """Documented: the value still gets repaired, it just carries no note."""
    out = scrub(on_flags="note").invoke({"desc": CAPTCHA})
    assert out == {"desc": CAPTCHA}


def test_note_rules_can_be_widened():
    out = scrub(on_flags="note", note_rules=["placeholder.null_high_confidence"]).invoke(
        '[{"stock": "N/A"}]'
    )
    assert "[scrubkit]" in out


# -- the two surfaces agree -----------------------------------------------

def test_scrub_and_the_middleware_clean_identically():
    from langchain_scrubkit import ScrubkitMiddleware
    from .test_middleware import make_result, run

    text = 'CafÃ© <b>Noir</b>&nbsp;'
    assert scrub().invoke(text) == run(ScrubkitMiddleware(), make_result(text)).content
