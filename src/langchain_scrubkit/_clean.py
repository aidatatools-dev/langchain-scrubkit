"""Shape-safe cleaning helpers. No LangChain import lives here on purpose:
this module is the part that must be provably correct on its own, so it is
testable without building an agent.

Two problems are solved here, and neither is obvious from scrubkit's API.

1. `scrubkit.clean()` infers the format of what it is given. Handed a string
   it decides between JSON, CSV and plain text, and it returns the shape it
   inferred -- so a JSON string comes back as a `list`, and a CSV string
   comes back as a `list` too. A tool result whose `content` is a `str` must
   stay a `str`, so we never let that inference decide the return type.

2. Handed a top-level list, scrubkit 0.1.0 keeps only the dict items and
   silently drops the rest: `["a", "b"]` cleans to `[]`. Wrapping the value
   in a dict sidesteps this entirely -- the recursive walker handles nested
   lists correctly, including scalars, `None` and mixed content. Every
   public function here goes through `clean_value`, so nothing in this
   package can hit that path.
"""
from __future__ import annotations

import json
from typing import Any

from scrubkit import clean

# The wrapper key. Its own name is never at risk: even with repair_keys=True
# it is already clean, so it round-trips untouched.
_WRAP = "value"

# scrubkit reports the wrapped value as row 0's `value` field, so every path
# it produces starts with this. That is our plumbing, not the caller's data,
# and it must never reach a message the model reads.
_WRAP_PREFIX = f"[0].{_WRAP}"


def public_path(path: str) -> str:
    """Strip the wrapper from a scrubkit path, back to the caller's own.

    `[0].value` is the whole tool result and becomes `""`; `[0].value[2].title`
    was really `[2].title` all along.
    """
    if not path or not path.startswith(_WRAP_PREFIX):
        return path
    rest = path[len(_WRAP_PREFIX):]
    return rest[1:] if rest.startswith(".") else rest


def build_options(
    placeholder_policy: str,
    drop_exact_duplicates: bool,
    coerce_numeric_text: bool,
    repair_keys: bool,
    trim_whitespace: bool,
    detect_duplicates: bool,
) -> dict[str, Any]:
    """Assemble the scrubkit options, and reject a bad one immediately.

    Shared by the middleware and the runnable so the two surfaces cannot
    drift apart. The trial call is what turns a typo in a keyword into an
    error at construction rather than an hour into a long-running agent.
    """
    options: dict[str, Any] = {
        "placeholder_policy": placeholder_policy,
        "drop_exact_duplicates": drop_exact_duplicates,
        "coerce_numeric_text": coerce_numeric_text,
        "repair_keys": repair_keys,
        "trim_whitespace": trim_whitespace,
        "detect_duplicates": detect_duplicates,
    }
    clean("", **options)
    return options


def clean_value(value: Any, options: dict[str, Any]) -> tuple[Any, Any]:
    """Clean any JSON-shaped value, losing nothing.

    Returns (cleaned_value, scrubkit_result). The result carries `.flags`,
    which the middleware needs to tell the model that an extraction failed.
    """
    result = clean({_WRAP: value}, **options)
    return result.data[_WRAP], result


def clean_text(text: str, options: dict[str, Any]) -> tuple[str, Any]:
    """Clean a string, and give back a string.

    A JSON document is parsed, cleaned value by value, then re-serialised.
    That is worth the round trip: cleaning a whole JSON blob as one opaque
    string is markedly worse, because the mojibake round-trip has to succeed
    over the entire document at once, and a `<` inside a legitimate value
    starts to look like markup.

    Anything else -- prose, CSV, HTML, Markdown -- is cleaned as one opaque
    value. In particular we do NOT let scrubkit recognise CSV here: it would
    return parsed rows, turning a CSV tool result into JSON behind the
    caller's back.

    When nothing needed repairing the original string is returned unchanged,
    byte for byte. Re-serialising a JSON document normalises its whitespace,
    and it would be wrong to do that to a document that was already clean.
    """
    stripped = text.strip()
    if stripped[:1] in ("[", "{"):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            pass  # looks like JSON, is not: fall through and treat as text
        else:
            cleaned, result = clean_value(parsed, options)
            if not result.changes:
                return text, result
            return json.dumps(cleaned, ensure_ascii=False), result

    cleaned, result = clean_value(text, options)
    if not isinstance(cleaned, str):  # unreachable via clean_value; belt and braces
        return text, result
    return cleaned, result


def clean_any(value: Any, options: dict[str, Any]) -> tuple[Any, Any]:
    """Clean whatever a chain happens to be carrying at this point.

    A string is treated as a document, so it comes back a string. Anything
    else -- a row, a list of rows, a nested structure -- is walked as data.

    This is deliberately not `clean_content`: that one is written for a tool
    message, where a list means content blocks and a dict is not text at
    all. In a chain a dict is usually the scraped record itself, and passing
    it through untouched would clean nothing at all.
    """
    if isinstance(value, str):
        return clean_text(value, options)
    return clean_value(value, options)


def clean_content(
    content: Any, options: dict[str, Any]
) -> tuple[Any, list[Any]]:
    """Clean a `ToolMessage.content`, whichever of its two shapes it has.

    `content` is typed `str | list[str | dict]` in langchain-core. The list
    form carries content blocks, and only the text ones are ours to touch:
    an image or audio block holds a payload that is not prose, and running a
    text repairer over base64 would be reckless.

    Returns (new_content, results) where `results` are the scrubkit results,
    one per cleaned part, so flags can be collected across all of them.
    """
    if isinstance(content, str):
        cleaned, result = clean_text(content, options)
        return cleaned, [result]

    if isinstance(content, list):
        results: list[Any] = []
        out: list[Any] = []
        changed = False
        for block in content:
            if isinstance(block, str):
                cleaned, result = clean_text(block, options)
                results.append(result)
                changed = changed or cleaned != block
                out.append(cleaned)
            elif isinstance(block, dict) and block.get("type") == "text" \
                    and isinstance(block.get("text"), str):
                cleaned, result = clean_text(block["text"], options)
                results.append(result)
                if cleaned != block["text"]:
                    changed = True
                    block = {**block, "text": cleaned}
                out.append(block)
            else:
                out.append(block)  # image, audio, tool_use, anything else
        return (out if changed else content), results

    # Numbers, None, or anything else a tool might have put there: not text,
    # not ours to touch.
    return content, []
