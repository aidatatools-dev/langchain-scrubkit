"""The middleware itself: clean a tool result the moment it is produced."""
from __future__ import annotations

from typing import Any, Awaitable, Callable, Iterable, Sequence

from langchain.agents.middleware import AgentMiddleware
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import ToolMessage

from ._clean import build_options, clean_content
from ._notes import (
    EXTRACTION_FAILURE_RULES,
    ExtractionFailedError,
    append_note,
    collect_flags,
    render_note,
)

__all__ = ["ScrubkitMiddleware"]

_ON_FLAGS = ("note", "ignore", "raise")


class ScrubkitMiddleware(AgentMiddleware):
    """Repair tool results before the model ever reads them.

    Scraped data reaches an agent through tool results, and it arrives
    broken: mis-encoded (`CafÃ©` for `Café`), full of leftover markup,
    carrying zero-width characters that break every later comparison. A
    model handed that text reasons about the damage as though it were
    content, and there is no later stage that can undo the confusion.

    This middleware hooks `wrap_tool_call`, so the repair happens at the
    source -- the conversation never contains the broken version:

        from langchain.agents import create_agent
        from langchain_scrubkit import ScrubkitMiddleware

        agent = create_agent(
            model="...",
            tools=[scrape_products],
            middleware=[ScrubkitMiddleware()],
        )

    Only scrubkit's AUTO tier runs by default: seven rules that provably
    cannot change a value's meaning, its type, or the shape of your data.
    Everything riskier stays off unless you ask for it by name, and the
    rules that could destroy a legitimate value are never available at all.
    `"None"` stays a surname, `"NA"` stays Namibia, a Persian ZWNJ and an
    emoji joiner survive, and a captcha wall is reported rather than
    quietly deleted.

    Args:
      apply_to_tool_results: clean tool results. On by default -- it is the
        whole point of the middleware.
      tools: only clean results from these tool names. `None` (default)
        cleans every tool. Name a subset when only some of your tools reach
        the open web; a calculator or a SQL tool has nothing to repair.
      on_flags: what to do when a tool result turns out to be a bot wall or
        an error page rather than content.

        - `"note"` (default) appends one short line to the result telling
          the model the extraction failed and that it should re-run the tool
          rather than reason about the text. Without it the model reads
          "Access denied" as data and answers confidently from nothing.
        - `"ignore"` changes nothing; the repair still happens.
        - `"raise"` raises `ExtractionFailedError` instead, for pipelines
          that would rather stop than continue on a failed scrape.
      note_rules: which scrubkit rules trigger the behaviour above. Defaults
        to the extraction-failure family only. Widening this is possible but
        rarely wise: scrubkit's other flags are decisions for a data
        engineer, and putting them in front of the model costs tokens on
        every turn without changing what the agent should do.
      placeholder_policy: passed to scrubkit. `"flag"` (default) reports
        `"N/A"`-style markers and changes nothing.
      drop_exact_duplicates: passed to scrubkit. Off by default: removing
        rows changes every count computed downstream.
      coerce_numeric_text: passed to scrubkit. Off by default: it changes a
        value's type.
      repair_keys: passed to scrubkit. Off by default: it changes the shape
        of the data the model is about to read.
      trim_whitespace: passed to scrubkit. On by default (AUTO tier).
      detect_duplicates: passed to scrubkit. **Off by default here**, unlike
        scrubkit's own default. Duplicate scanning profiles every row on
        every call, and this code runs in the agent's hot path once per tool
        call; paying that cost for a report nothing currently reads would be
        a poor trade. Turn it on if you want the scan.

    Raises:
      ValueError: on an invalid option, at construction time rather than on
        the first tool call -- a typo in a keyword should not surface an hour
        into a long-running agent.
    """

    def __init__(
        self,
        *,
        apply_to_tool_results: bool = True,
        tools: Sequence[str] | None = None,
        on_flags: str = "note",
        note_rules: Iterable[str] | None = None,
        placeholder_policy: str = "flag",
        drop_exact_duplicates: bool = False,
        coerce_numeric_text: bool = False,
        repair_keys: bool = False,
        trim_whitespace: bool = True,
        detect_duplicates: bool = False,
    ) -> None:
        super().__init__()
        if on_flags not in _ON_FLAGS:
            raise ValueError(
                f"on_flags must be one of {_ON_FLAGS!r}, got {on_flags!r}"
            )
        self.apply_to_tool_results = apply_to_tool_results
        self.tool_names: frozenset[str] | None = (
            frozenset(tools) if tools is not None else None
        )
        self.on_flags = on_flags
        self.note_rules: frozenset[str] = (
            frozenset(note_rules) if note_rules is not None
            else EXTRACTION_FAILURE_RULES
        )
        # Shared with scrub(); fails now, loudly, on a bad option.
        self._options: dict[str, Any] = build_options(
            placeholder_policy, drop_exact_duplicates, coerce_numeric_text,
            repair_keys, trim_whitespace, detect_duplicates,
        )

    # -- hooks ------------------------------------------------------------

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Any],
    ) -> Any:
        return self._process(request, handler(request))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[Any]],
    ) -> Any:
        return self._process(request, await handler(request))

    # -- internals --------------------------------------------------------

    def _targets(self, request: ToolCallRequest) -> bool:
        """Is this call one we were asked to clean?"""
        if not self.apply_to_tool_results:
            return False
        if self.tool_names is None:
            return True
        return request.tool_call.get("name") in self.tool_names

    def _process(self, request: ToolCallRequest, result: Any) -> Any:
        """Clean a tool result, or hand back exactly what we were given.

        A `Command` passes through untouched. It can redirect the graph and
        carry state updates of its own, and rewriting one from here would be
        reaching well past what a cleaner should be allowed to do.

        Nothing raised here is allowed to escape: a middleware that breaks
        an agent because a repair failed is worse than one that skipped the
        repair. On any error the original result is returned unchanged.
        """
        if not isinstance(result, ToolMessage) or not self._targets(request):
            return result

        try:
            cleaned, results = clean_content(result.content, self._options)
            flags = (
                [] if self.on_flags == "ignore"
                else collect_flags(results, self.note_rules)
            )
        except Exception:  # noqa: BLE001 -- see the docstring above
            return result

        # Deliberately outside the guard above: when the caller asked to be
        # stopped on a failed extraction, stopping is the correct outcome,
        # not something to swallow.
        if flags and self.on_flags == "raise":
            raise ExtractionFailedError(
                [f.get("path", "") for f in flags],
                flags[0].get("reason", "extraction failure detected"),
            )

        if flags and self.on_flags == "note":
            cleaned = append_note(cleaned, render_note(flags))

        if cleaned is result.content:
            return result
        return result.model_copy(update={"content": cleaned})
