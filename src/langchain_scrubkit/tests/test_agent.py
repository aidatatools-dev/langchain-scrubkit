"""End to end, through a real agent.

The unit tests prove the pieces. This one proves the claim a user actually
cares about: run an agent whose tool returns broken text, and the message
the model receives is repaired.

The model here is a scripted stand-in rather than a real one -- no API key,
no network, no cost, and the assertions stay deterministic. None of
langchain's own fakes implement `bind_tools`, which an agent requires, so
the twenty lines below fill that gap.
"""
from __future__ import annotations

import asyncio
from typing import Any, Sequence

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool

from langchain_scrubkit import ScrubkitMiddleware

DIRTY = "CafÃ© <b>Noir</b>&nbsp;"
CLEAN = "Café Noir"


@tool
def scrape(url: str) -> str:
    """Scrape a page and return its text."""
    return DIRTY


class ScriptedModel(BaseChatModel):
    """Replays a fixed list of replies, and accepts tool binding."""

    replies: list[AIMessage]
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "ScriptedModel":
        return self  # the script already decides what gets called

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return ChatResult(generations=[ChatGeneration(message=reply)])


def build(middleware):
    model = ScriptedModel(
        replies=[
            AIMessage(
                content="",
                tool_calls=[{"name": "scrape", "args": {"url": "x"}, "id": "c1",
                             "type": "tool_call"}],
            ),
            AIMessage(content="done"),
        ]
    )
    return create_agent(model=model, tools=[scrape], middleware=middleware)


def tool_messages(result) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


def test_without_the_middleware_the_broken_text_reaches_the_conversation():
    """The control: this is exactly what the middleware exists to prevent."""
    result = build([]).invoke({"messages": [{"role": "user", "content": "go"}]})
    assert tool_messages(result)[0].content == DIRTY


def test_with_the_middleware_the_conversation_only_ever_holds_clean_text():
    result = build([ScrubkitMiddleware()]).invoke(
        {"messages": [{"role": "user", "content": "go"}]}
    )
    messages = tool_messages(result)
    assert len(messages) == 1
    assert messages[0].content == CLEAN
    assert messages[0].tool_call_id == "c1"


def test_the_same_holds_on_the_async_path():
    # asyncio.run rather than an async test: see the note in test_middleware.
    result = asyncio.run(
        build([ScrubkitMiddleware()]).ainvoke(
            {"messages": [{"role": "user", "content": "go"}]}
        )
    )
    assert tool_messages(result)[0].content == CLEAN


def test_targeting_another_tool_leaves_this_one_alone():
    result = build([ScrubkitMiddleware(tools=["something_else"])]).invoke(
        {"messages": [{"role": "user", "content": "go"}]}
    )
    assert tool_messages(result)[0].content == DIRTY


def test_the_agent_still_completes_normally():
    """Cleaning must not disturb the loop: the run still ends on the
    model's final answer."""
    result = build([ScrubkitMiddleware()]).invoke(
        {"messages": [{"role": "user", "content": "go"}]}
    )
    assert result["messages"][-1].content == "done"
