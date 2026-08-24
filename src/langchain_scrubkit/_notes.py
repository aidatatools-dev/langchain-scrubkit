"""Turning a scrubkit flag into something an agent can act on.

scrubkit reports a great deal that a data engineer wants and an agent
cannot use: ambiguous placeholders, near-duplicate rows, refused numeric
coercion, NFKC candidates. Feeding all of that back into the model on every
tool call would cost tokens on every turn and bury the one thing that
actually changes what the agent should do next.

So only one family is surfaced by default: the flags that mean *this is not
page content, the extraction failed*. That is the case where saying nothing
is genuinely harmful -- the model reads "Access denied", treats it as data,
and reasons its way to a confident wrong answer. Everything else stays in
the report, available to anyone who asks for it, and out of the context
window.
"""
from __future__ import annotations

from typing import Any, Iterable, Sequence

from ._clean import public_path

# The extraction never happened: captcha wall, error page, cookie gate,
# "enable JavaScript". scrubkit's own wording for this rule is "the content
# was never captured -- re-scrape this record", which is precisely the thing
# an agent can act on.
EXTRACTION_FAILURE_RULES: frozenset[str] = frozenset({"boilerplate.flag"})

_PREFIX = "[scrubkit]"
_MAX_PATHS = 5


class ExtractionFailedError(RuntimeError):
    """Raised, when asked to, instead of letting a failed scrape through.

    For pipelines that would rather stop than have an agent reason about a
    captcha page. Only raised when `on_flags="raise"`.
    """

    def __init__(self, paths: Sequence[str], reason: str) -> None:
        self.paths = [p for p in paths if p]
        self.reason = reason
        where = f" at {', '.join(self.paths[:_MAX_PATHS])}" if self.paths else ""
        super().__init__(
            f"tool result looks like a failed extraction{where}: {reason}"
        )


def collect_flags(results: Iterable[Any], rules: frozenset[str]) -> list[dict]:
    """Every flag from every cleaned part whose rule is one we surface.

    Paths are rewritten back to the caller's own shape on the way out: the
    wrapper this package uses internally is not something a model should
    ever be shown.
    """
    found: list[dict] = []
    for result in results:
        for flag in getattr(result, "flags", ()):
            if flag.get("rule") in rules:
                found.append({**flag, "path": public_path(flag.get("path", ""))})
    return found


def render_note(flags: Sequence[dict]) -> str:
    """One short line the model can act on. Brevity is the whole point --
    this lands in the context window of every turn that follows.

    The phrase that triggered the flag is quoted, and that is not decoration.
    scrubkit detects a bot wall by matching phrases, so a product genuinely
    called "CAPTCHA Solver Pro" or an article titled "A guide to CAPTCHA
    design" trips the same rule as a real captcha page. Naming the trigger
    turns a bare assertion into evidence: a model that can see both the text
    and the reason it was flagged is able to disagree with us, which on a
    false positive is exactly what it should do.
    """
    paths = [f.get("path") for f in flags if f.get("path")]
    where = ""
    if len(flags) == 1 and paths:
        where = f" at {paths[0]}"
    elif len(flags) > 1:
        shown = ", ".join(str(p) for p in paths[:_MAX_PATHS])
        more = f" and {len(paths) - _MAX_PATHS} more" if len(paths) > _MAX_PATHS else ""
        where = f" at {shown}{more}" if shown else ""

    phrases = sorted({
        (f.get("detail") or {}).get("phrase_matched")
        for f in flags
    } - {None, ""})
    triggered = f" (matched {', '.join(repr(p) for p in phrases)})" if phrases else ""

    subject = "This tool result looks like" if len(flags) == 1 else \
              f"{len(flags)} values in this tool result look like"
    return (
        f"{_PREFIX} {subject} what a bot wall or error page returns"
        f"{triggered}{where}, not the page's content. The extraction probably "
        f"failed: re-run the tool or try another source rather than treating "
        f"the text above as data. If the text is genuinely about that phrase, "
        f"ignore this note."
    )


def append_note(content: Any, note: str) -> Any:
    """Put the note where the model will actually read it: in the content.

    Anywhere else -- additional_kwargs, response_metadata -- is invisible to
    the model, which would defeat the purpose entirely.
    """
    if isinstance(content, str):
        return f"{content}\n\n{note}" if content else note
    if isinstance(content, list):
        return [*content, {"type": "text", "text": note}]
    return content  # nowhere sensible to put it
