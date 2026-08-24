"""The middleware itself: what it cleans, what it leaves alone, and what it
does when something goes wrong."""
from __future__ import annotations

import asyncio

import pytest
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from langchain_scrubkit import ScrubkitMiddleware


def make_request(tool_name: str = "scrape") -> ToolCallRequest:
    return ToolCallRequest(
        tool_call={"name": tool_name, "args": {}, "id": "call-1", "type": "tool_call"},
        tool=None,
        state={},
        runtime=None,
    )


def make_result(content, tool_name: str = "scrape") -> ToolMessage:
    return ToolMessage(content=content, tool_call_id="call-1", name=tool_name)


def run(mw: ScrubkitMiddleware, result, tool_name: str = "scrape"):
    return mw.wrap_tool_call(make_request(tool_name), lambda _req: result)


# -- the core behaviour ---------------------------------------------------

def test_a_dirty_tool_result_reaches_the_model_clean():
    out = run(ScrubkitMiddleware(), make_result("CafÃ© <b>Noir</b>&nbsp;"))
    assert out.content == "Café Noir"


def test_the_message_identity_is_preserved():
    """Rewriting the content must not detach the reply from its call."""
    out = run(ScrubkitMiddleware(), make_result("CafÃ©"))
    assert out.tool_call_id == "call-1"
    assert out.name == "scrape"
    assert isinstance(out, ToolMessage)


def test_a_clean_result_is_returned_as_the_very_same_object():
    original = make_result("Café Noir")
    out = run(ScrubkitMiddleware(), original)
    assert out is original


def test_json_content_stays_a_string():
    out = run(ScrubkitMiddleware(), make_result('[{"t": "CafÃ©"}]'))
    assert isinstance(out.content, str)
    assert "Café" in out.content


def test_content_blocks_are_handled():
    out = run(ScrubkitMiddleware(), make_result([{"type": "text", "text": "CafÃ©"}]))
    assert out.content == [{"type": "text", "text": "Café"}]


# -- targeting ------------------------------------------------------------

def test_only_the_named_tools_are_cleaned():
    mw = ScrubkitMiddleware(tools=["scrape"])
    assert run(mw, make_result("CafÃ©"), "scrape").content == "Café"
    assert run(mw, make_result("CafÃ©"), "calculator").content == "CafÃ©"


def test_cleaning_can_be_switched_off_entirely():
    mw = ScrubkitMiddleware(apply_to_tool_results=False)
    assert run(mw, make_result("CafÃ©")).content == "CafÃ©"


# -- what must never be touched -------------------------------------------

def test_a_command_passes_through_untouched():
    command = Command(update={"messages": []})
    assert run(ScrubkitMiddleware(), command) is command


def test_a_failure_inside_the_cleaner_never_breaks_the_run(monkeypatch):
    """A middleware that kills an agent because a repair failed is worse
    than one that skipped the repair."""
    import langchain_scrubkit.middleware as mod

    def boom(*_a, **_k):
        raise RuntimeError("cleaner exploded")

    monkeypatch.setattr(mod, "clean_content", boom)
    original = make_result("CafÃ©")
    out = run(ScrubkitMiddleware(), original)
    assert out is original


# -- options --------------------------------------------------------------

def test_an_invalid_option_is_rejected_at_construction_time():
    with pytest.raises(ValueError, match="placeholder_policy"):
        ScrubkitMiddleware(placeholder_policy="null_hgih_confidence")


def test_options_reach_scrubkit():
    dirty = '[{"stock": "N/A"}, {"stock": "12"}, {"stock": "3"}]'
    assert "N/A" in run(ScrubkitMiddleware(), make_result(dirty)).content
    out = run(ScrubkitMiddleware(placeholder_policy="null_all"), make_result(dirty))
    assert "N/A" not in out.content


def test_placeholders_that_are_real_values_survive_every_policy():
    dirty = '[{"vendor": "None", "country": "NA"}]'
    for policy in ("flag", "null_high_confidence"):
        out = run(ScrubkitMiddleware(placeholder_policy=policy), make_result(dirty))
        assert "None" in out.content and "NA" in out.content


# -- async ----------------------------------------------------------------
#
# Driven with asyncio.run rather than an async test function on purpose: the
# suite ships inside the installed package, so it runs with pytest's rootdir
# somewhere else entirely and this project's pytest configuration is not
# read. Depending on a plugin's mode here would mean these tests quietly
# fail for the very people we wrote them for.

def test_the_async_hook_cleans_too():
    async def handler(_req):
        return make_result("CafÃ© <b>Noir</b>&nbsp;")

    out = asyncio.run(ScrubkitMiddleware().awrap_tool_call(make_request(), handler))
    assert out.content == "Café Noir"


def test_the_async_hook_honours_targeting():
    async def handler(_req):
        return make_result("CafÃ©")

    mw = ScrubkitMiddleware(tools=["other"])
    out = asyncio.run(mw.awrap_tool_call(make_request("scrape"), handler))
    assert out.content == "CafÃ©"
