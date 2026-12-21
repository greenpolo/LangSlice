"""``anthropic-api``: Claude through the Anthropic API, on ADK's ``AnthropicLlm``.

It adds the key (``ANTHROPIC_API_KEY``, else ``~/.langslice/anthropic_api_key``), reasoning
effort as ``output_config.effort`` with adaptive thinking, summarized thinking text (newer
models omit it by default) and prompt caching on the system prompt and the newest message."""

from __future__ import annotations

import copy
import os
from functools import cached_property
from typing import Any, ClassVar

from google.adk.models.anthropic_llm import AnthropicLlm

from langslice.providers.table import REASONING_EFFORTS, provider

_PROVIDER = provider("anthropic-api")
KEY_FILE = _PROVIDER.key_file_path()
MAX_TOKENS = 16000
_EPHEMERAL = {"type": "ephemeral"}


def api_key() -> str:
    """The Anthropic API key: the environment's, else :data:`KEY_FILE`'s."""
    key = (os.environ.get(_PROVIDER.key_env[0]) or "").strip()
    if not key and KEY_FILE is not None and KEY_FILE.is_file():
        key = KEY_FILE.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(
            f"No Anthropic API key: set ANTHROPIC_API_KEY or write the key to {KEY_FILE}"
        )
    return key


def _mark_last_block(messages: list[Any]) -> list[Any]:
    """*messages* with a cache breakpoint on the newest message's last block."""
    if not messages:
        return messages
    out = list(messages)
    last = dict(out[-1])
    content = last.get("content")
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]
    if isinstance(content, list) and content:
        blocks = [dict(b) if isinstance(b, dict) else b for b in content]
        if isinstance(blocks[-1], dict) and blocks[-1].get("type") not in (
            "thinking",
            "redacted_thinking",
        ):
            blocks[-1] = {**blocks[-1], "cache_control": _EPHEMERAL}
        last["content"] = blocks
    out[-1] = last
    return out


class AnthropicApiLlm(AnthropicLlm):
    """ADK ``AnthropicLlm`` with LangSlice's key lookup, effort and prompt caching.
    ``provider`` names the table row that bills it."""

    provider: ClassVar[str] = "anthropic-api"

    max_tokens: int = MAX_TOKENS
    reasoning_effort: str | None = None

    def _build_anthropic_kwargs(
        self,
        llm_request,
        messages,
        tools,
        tool_choice,
        thinking,
        *,
        client=None,
        transient_message_indices=(),
    ):
        kwargs = super()._build_anthropic_kwargs(
            llm_request,
            messages,
            tools,
            tool_choice,
            thinking,
            client=client,
            transient_message_indices=transient_message_indices,
        )
        effort = self.reasoning_effort
        if effort and "output_config" not in kwargs:
            if effort not in REASONING_EFFORTS:
                raise ValueError(
                    f"Unknown reasoning effort {effort!r} for Claude: "
                    f"use one of {REASONING_EFFORTS}"
                )
            kwargs["output_config"] = {"effort": effort}
            if not isinstance(kwargs.get("thinking"), dict):
                kwargs["thinking"] = {"type": "adaptive"}
            for name in ("temperature", "top_p", "top_k"):
                kwargs.pop(name, None)
        thinking_param = kwargs.get("thinking")
        if (
            isinstance(thinking_param, dict)
            and thinking_param.get("type") == "adaptive"
            and "display" not in thinking_param
        ):
            kwargs["thinking"] = {**thinking_param, "display": "summarized"}
        system = kwargs.get("system")
        if isinstance(system, str) and system:
            kwargs["system"] = [{"type": "text", "text": system, "cache_control": _EPHEMERAL}]
        kwargs["messages"] = _mark_last_block(copy.copy(kwargs.get("messages") or []))
        return kwargs

    @cached_property
    def _anthropic_client(self):
        import httpx2 as httpx
        from anthropic import AsyncAnthropic

        proxy = next(
            (
                os.environ[n]
                for n in ("HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy")
                if os.environ.get(n)
            ),
            None,
        )
        options: dict[str, Any] = {"proxy": proxy} if proxy else {}
        http_client = httpx.AsyncClient(
            trust_env=False, timeout=httpx.Timeout(600.0, connect=15.0), **options
        )
        return AsyncAnthropic(api_key=api_key(), max_retries=4, http_client=http_client)
