"""on_flags, through the middleware and through a real agent.

The behaviour under test is the one that distinguishes this package: an
agent handed a captcha page should be told so, rather than left to reason
about it as though it were content.
"""
from __future__ import annotations

import asyncio

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from langchain_scrubkit import ExtractionFailedError, ScrubkitMiddleware

from .test_agent import ScriptedModel
from .test_middleware import make_request, make_result, run

CAPTCHA = "Please wait, verifying you are human"
BLOCKED = '[{"t": "Access denied"}, {"t": "CafÃ©"}, {"t": "Enable JavaScript to view this page."}]'


# -- the default: say something useful ------------------------------------

def test_a_failed_scrape_is_reported_to_the_model():
    out = run(ScrubkitMiddleware(), make_result(CAPTCHA))
    assert CAPTCHA in out.content
    assert "[scrubkit]" in out.content
    assert "extraction probably failed" in out.content


def test_the_original_text_is_kept_not_replaced():
    """The model should still be able to see what came back."""
    out = run(ScrubkitMiddleware(), make_result(CAPTCHA))
    assert out.content.startswith(CAPTCHA)


def test_several_failures_are_summarised_with_their_locations():
    out = run(ScrubkitMiddleware(), make_result(BLOCKED))
    assert "2 values in this tool result look like" in out.content
    assert "[0].t" in out.content and "[2].t" in out.content
    assert "Café" in out.content  # the repair still happened


def test_the_note_never_shows_the_internal_wrapper():
    out = run(ScrubkitMiddleware(), make_result(BLOCKED))
    note = out.content.split("[scrubkit]")[1]
    assert "[0].value" not in note


# -- no false positives ---------------------------------------------------

def test_ordinary_content_gets_no_note():
    out = run(ScrubkitMiddleware(), make_result("CafÃ© <b>Noir</b>&nbsp;"))
    assert out.content == "Café Noir"


def test_other_scrubkit_flags_do_not_reach_the_model():
    """Placeholders and refused coercion are a data engineer's business.
    Putting them in front of the model costs tokens every turn and changes
    nothing about what the agent should do."""
    dirty = '[{"stock": "N/A", "price": "12,50"}, {"stock": "12", "price": "9,00"}]'
    out = run(ScrubkitMiddleware(coerce_numeric_text=True), make_result(dirty))
    assert "[scrubkit]" not in out.content


def test_a_product_that_mentions_a_captcha_is_flagged_but_the_note_says_why():
    """DOCUMENTED LIMITATION, asserted so it cannot get worse silently.

    scrubkit detects a bot wall by matching phrases, with no notion of
    context, so a product genuinely called "CAPTCHA Solver Pro" trips the
    same rule as a real captcha page. We do not second-guess that detection
    -- reimplementing it here would be a second, divergent frontier. What we
    do instead is name the trigger, so the model can see the evidence and
    disagree with us.
    """
    out = run(ScrubkitMiddleware(), make_result('[{"title": "CAPTCHA Solver Pro"}]'))
    assert "[scrubkit]" in out.content
    assert "matched 'captcha'" in out.content
    assert "ignore this note" in out.content
    assert "CAPTCHA Solver Pro" in out.content  # the data itself is untouched


def test_the_note_hedges_rather_than_asserts():
    """A false positive must not read like a certainty."""
    out = run(ScrubkitMiddleware(), make_result(CAPTCHA))
    assert "looks like" in out.content
    assert "probably failed" in out.content


# -- the other two modes --------------------------------------------------

def test_ignore_repairs_but_stays_silent():
    out = run(ScrubkitMiddleware(on_flags="ignore"), make_result(BLOCKED))
    assert "[scrubkit]" not in out.content
    assert "Café" in out.content


def test_raise_stops_the_call():
    with pytest.raises(ExtractionFailedError) as excinfo:
        run(ScrubkitMiddleware(on_flags="raise"), make_result(CAPTCHA))
    assert "failed extraction" in str(excinfo.value)


def test_raise_is_not_swallowed_by_the_safety_net():
    """The middleware swallows its own errors on purpose. This one must get
    past that, because stopping is what the caller asked for."""
    with pytest.raises(ExtractionFailedError):
        run(ScrubkitMiddleware(on_flags="raise"), make_result(BLOCKED))


def test_raise_stays_quiet_on_healthy_content():
    out = run(ScrubkitMiddleware(on_flags="raise"), make_result("CafÃ©"))
    assert out.content == "Café"


def test_an_invalid_mode_is_rejected_at_construction_time():
    with pytest.raises(ValueError, match="on_flags"):
        ScrubkitMiddleware(on_flags="shout")


# -- interaction with the rest of the middleware --------------------------

def test_a_note_becomes_a_block_in_block_content():
    out = run(ScrubkitMiddleware(), make_result([{"type": "text", "text": CAPTCHA}]))
    assert len(out.content) == 2
    assert out.content[1]["type"] == "text"
    assert "[scrubkit]" in out.content[1]["text"]


def test_the_message_identity_survives_the_note():
    out = run(ScrubkitMiddleware(), make_result(CAPTCHA))
    assert out.tool_call_id == "call-1"
    assert isinstance(out, ToolMessage)


def test_an_untargeted_tool_is_never_annotated():
    mw = ScrubkitMiddleware(tools=["other"])
    assert run(mw, make_result(CAPTCHA), "scrape").content == CAPTCHA


def test_note_rules_can_be_widened():
    mw = ScrubkitMiddleware(note_rules=["placeholder.null_high_confidence"])
    out = run(mw, make_result('[{"stock": "N/A"}]'))
    assert "[scrubkit]" in out.content


def test_the_async_path_notes_too():
    async def handler(_req):
        return make_result(CAPTCHA)

    out = asyncio.run(ScrubkitMiddleware().awrap_tool_call(make_request(), handler))
    assert "[scrubkit]" in out.content


# -- through a real agent -------------------------------------------------

@tool
def blocked_scrape(url: str) -> str:
    """Scrape a page that is behind a bot wall."""
    return CAPTCHA


def build(middleware):
    model = ScriptedModel(
        replies=[
            AIMessage(content="", tool_calls=[{"name": "blocked_scrape",
                                               "args": {"url": "x"}, "id": "c1",
                                               "type": "tool_call"}]),
            AIMessage(content="done"),
        ]
    )
    return create_agent(model=model, tools=[blocked_scrape], middleware=middleware)


def test_the_agent_is_told_the_scrape_failed():
    result = build([ScrubkitMiddleware()]).invoke(
        {"messages": [{"role": "user", "content": "go"}]}
    )
    tool_msg = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
    assert "[scrubkit]" in tool_msg.content
    assert "re-run the tool" in tool_msg.content


def test_without_the_note_the_agent_sees_only_the_bot_wall():
    """The control: this is the confident-wrong-answer path."""
    result = build([ScrubkitMiddleware(on_flags="ignore")]).invoke(
        {"messages": [{"role": "user", "content": "go"}]}
    )
    tool_msg = [m for m in result["messages"] if isinstance(m, ToolMessage)][0]
    assert tool_msg.content == CAPTCHA
