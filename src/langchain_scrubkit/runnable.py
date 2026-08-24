"""`scrub()` -- the same cleaning, for chains that are composed by hand.

Not every LangChain program is an agent. A chain built with `|` has no tool
loop for middleware to hook into, and the middleware's whole premise (there
is a tool result, and a model about to read it) does not apply. What does
apply is the cleaning itself:

    chain = scraper | scrub() | prompt | model
"""
from __future__ import annotations

from typing import Any, Iterable

from langchain_core.runnables import Runnable, RunnableLambda

from ._clean import build_options, clean_any
from ._notes import (
    EXTRACTION_FAILURE_RULES,
    ExtractionFailedError,
    append_note,
    collect_flags,
    render_note,
)

__all__ = ["scrub"]

_ON_FLAGS = ("ignore", "note", "raise")


def scrub(
    *,
    on_flags: str = "ignore",
    note_rules: Iterable[str] | None = None,
    placeholder_policy: str = "flag",
    drop_exact_duplicates: bool = False,
    coerce_numeric_text: bool = False,
    repair_keys: bool = False,
    trim_whitespace: bool = True,
    detect_duplicates: bool = False,
) -> Runnable[Any, Any]:
    """A Runnable that repairs whatever passes through it.

        from langchain_scrubkit import scrub

        chain = scraper | scrub() | prompt | model

    Shape is preserved: a string comes back a string, a row comes back a
    row, a list of rows keeps every element it arrived with. Only scrubkit's
    AUTO tier runs unless you ask for more, exactly as in the middleware.

    Args:
      on_flags: what to do when the value turns out to be a bot wall or an
        error page rather than content.

        - `"ignore"` (default) repairs and says nothing. A chain has no
          conversation to annotate, so silence is the sensible default here
          -- unlike the middleware, where the model is about to read the
          text and needs telling.
        - `"raise"` raises `ExtractionFailedError`, which is the useful one
          in a pipeline: stop rather than write a captcha page into your
          vector store.
        - `"note"` appends the same line the middleware uses. It only has
          somewhere to go when the value is text; on a row or a list of rows
          there is nowhere sensible to put it and the value is returned
          repaired but unannotated.
      note_rules: which scrubkit rules trigger the above. Defaults to the
        extraction-failure family only.

    The remaining arguments are scrubkit's own and behave as they do there.

    Raises:
      ValueError: on an invalid option, when the Runnable is built.
    """
    if on_flags not in _ON_FLAGS:
        raise ValueError(f"on_flags must be one of {_ON_FLAGS!r}, got {on_flags!r}")

    options = build_options(
        placeholder_policy, drop_exact_duplicates, coerce_numeric_text,
        repair_keys, trim_whitespace, detect_duplicates,
    )
    rules = frozenset(note_rules) if note_rules is not None else EXTRACTION_FAILURE_RULES

    def _scrub(value: Any) -> Any:
        cleaned, result = clean_any(value, options)
        if on_flags == "ignore":
            return cleaned

        flags = collect_flags([result], rules)
        if not flags:
            return cleaned
        if on_flags == "raise":
            raise ExtractionFailedError(
                [f.get("path", "") for f in flags],
                flags[0].get("reason", "extraction failure detected"),
            )
        return append_note(cleaned, render_note(flags))

    # Named so it reads as itself in a trace rather than as `_scrub`.
    return RunnableLambda(_scrub, name="scrub")
