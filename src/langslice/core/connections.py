"""Provider names as the core compares them.

Plain strings, no provider imported, so the core can tell the GPT wording of a
prompt from the Gemini one without the providers layer.
"""

from __future__ import annotations


def canonical_provider(name: str) -> str:
    """A provider name, trimmed and lower-cased."""
    return (name or "").strip().lower()
