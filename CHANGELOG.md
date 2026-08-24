# Changelog

All notable changes to langchain-scrubkit are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/).

## [0.1.0] — unreleased

First release. Built against `langchain` 1.3.16 and verified against 1.0.0.

### Added

- `ScrubkitMiddleware` — repairs tool results through LangChain's
  `wrap_tool_call` hook, synchronous and asynchronous, with per-tool targeting.
  Handles both shapes of `ToolMessage.content` (`str` and content-block lists),
  and never touches an image or audio block.
- `on_flags` — when a tool result turns out to be a bot wall or an error page,
  the middleware can annotate it (`"note"`, the default), stay silent
  (`"ignore"`), or stop the run (`"raise"`, via `ExtractionFailedError`). The
  note quotes the phrase that triggered it and hedges rather than asserts, so a
  false positive stays arguable rather than authoritative.
- `scrub()` — the same cleaning as a Runnable, for chains composed by hand.
  Preserves shape and defaults to `on_flags="ignore"`.
- `EXTRACTION_FAILURE_RULES` and `ExtractionFailedError` are public.
- Test suite shipped inside the package: `python -m pytest --pyargs
  langchain_scrubkit` (101 tests, no network, no API key).

### Notes on behaviour

- Only scrubkit's AUTO tier runs by default; everything that could change a row
  count, a value's type or the schema is opt-in by name.
- User input and model output are left alone.
- A `Command` returned by a tool passes through untouched.
- Errors raised inside the cleaner are swallowed and the original result is
  returned: a failed repair must not end someone's agent run. `on_flags="raise"`
  is deliberately exempt, since stopping is what the caller asked for.
- A string is always returned as a string. A JSON tool result is parsed, cleaned
  value by value and re-serialised — but only when something actually changed,
  so a document that was already clean keeps its exact formatting. A CSV result
  is never turned into JSON.

### Known limitations

- Bot-wall detection matches phrases without regard to context, so a product
  called `CAPTCHA Solver Pro` or an article titled `A guide to CAPTCHA design`
  is flagged like a real captcha page. Nothing is deleted; the note names its
  trigger so the model can disagree.
- `on_flags="note"` has nowhere to put a note when `scrub()` is handed a row or
  a list of rows. The value is still repaired, just not annotated.
