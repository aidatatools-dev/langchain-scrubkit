"""LangChain middleware that cleans tool outputs with scrubkit.

    from langchain.agents import create_agent
    from langchain_scrubkit import ScrubkitMiddleware

    agent = create_agent(model, tools=[...], middleware=[ScrubkitMiddleware()])

Scraped data reaches an agent through tool results, and it arrives dirty:
mis-encoded (`CafÃ©`), full of leftover HTML, carrying invisible characters
that break every downstream comparison. A model that reads that text reasons
about the damage as if it were content.

This package repairs the tool result at the moment it is produced -- before
it enters the conversation -- using scrubkit's deterministic ruleset. No LLM
is involved, the same input always yields the same output, and a legitimate
value is never destroyed: "None" stays a surname, "NA" stays Namibia, and a
captcha wall is reported rather than silently deleted.
"""
from __future__ import annotations

from ._notes import EXTRACTION_FAILURE_RULES, ExtractionFailedError
from .middleware import ScrubkitMiddleware
from .runnable import scrub

__version__ = "0.1.0"

__all__ = [
    "ScrubkitMiddleware",
    "scrub",
    "ExtractionFailedError",
    "EXTRACTION_FAILURE_RULES",
    "__version__",
]
