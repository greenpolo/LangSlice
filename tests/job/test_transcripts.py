"""Claude Code's, Codex's and Antigravity's transcripts, read into one shape."""

from __future__ import annotations

import json

from langslice.job.transcripts import (
    App,
    copied_by,
    copy_name,
    first_user_message,
    folder_key,
    read_turn,
)

FOLDER = "C:\\data\\M04"
STAMP = "2026-12-12T20:35:55Z"


def _lines(*records: object) -> str:
    return "\n".join(json.dumps(record) for record in records) + "\n"


def test_claude_code_turn_gives_words_and_the_job_it_opened() -> None:
    turn = read_turn(
        {
            "type": "assistant",
            "timestamp": STAMP,
            "message": {
                "model": "claude-opus-5-5",
                "content": [
                    {"type": "thinking", "thinking": "Open it first."},
                    {"type": "text", "text": "Opening the job."},
                    {
                        "type": "tool_use",
                        "name": "mcp__plugin_langslice_langslice__start_job",
                        "input": {"image_folder": FOLDER},
                    },
                ],
            },
        }
    )
    assert turn is not None
    assert turn.model == "claude-opus-5-5"
    assert turn.summaries == ("Open it first.",)
    assert turn.messages == ("Opening the job.",)
    assert turn.opened == {folder_key(FOLDER)}


def test_codex_records_give_model_words_and_the_mcp_call() -> None:
    context = read_turn({"type": "turn_context", "timestamp": STAMP, "payload": {"model": "sol"}})
    said = read_turn(
        {
            "type": "response_item",
            "timestamp": STAMP,
            "payload": {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Opening the job."}],
            },
        }
    )
    called = read_turn(
        {
            "type": "event_msg",
            "timestamp": STAMP,
            "payload": {
                "type": "item_completed",
                "item": {
                    "type": "McpToolCall",
                    "server": "langslice",
                    "tool": "start_job",
                    "arguments": {"image_folder": FOLDER},
                },
            },
        }
    )
    assert context is not None and context.model == "sol"
    assert said is not None and said.messages == ("Opening the job.",)
    assert called is not None and called.opened == {folder_key(FOLDER)}


def test_antigravity_step_reads_quoted_tool_arguments() -> None:
    turn = read_turn(
        {
            "type": "PLANNER_RESPONSE",
            "created_at": STAMP,
            "model": "gemini-4-neon-high",
            "thinking": "Open it first.",
            "content": "Opening the job.",
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "Arguments": json.dumps({"image_folder": FOLDER}),
                        "ServerName": '"langslice_mcp"',
                        "ToolName": '"start_job"',
                    },
                }
            ],
        }
    )
    assert turn is not None
    assert turn.messages == ("Opening the job.",)
    assert turn.summaries == ("Open it first.",)
    assert turn.opened == {folder_key(FOLDER)}


def test_first_message_of_each_app() -> None:
    claude = _lines({"message": {"role": "user", "content": "Register it."}})
    antigravity = _lines(
        {
            "type": "SYSTEM_MESSAGE",
            "content": "<SYSTEM_MESSAGE>\n[Message] timestamp=x sender=y "
            "content=Register it.\n</SYSTEM_MESSAGE>",
        }
    )
    codex_subagent = _lines(
        {"type": "session_meta", "payload": {"thread_source": "subagent"}},
        {"type": "session_meta", "payload": {"thread_source": "user"}},
        {
            "type": "response_item",
            "payload": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "The parent's own prompt."}],
            },
        },
        {
            "type": "response_item",
            "payload": {
                "type": "agent_message",
                "content": [
                    {"type": "input_text", "text": "Message Type: NEW_TASK\nPayload:\n"},
                    {"type": "encrypted_content", "encrypted_content": "gAAAA"},
                ],
            },
        },
    )
    assert first_user_message(claude) == "Register it."
    assert first_user_message(antigravity) == "Register it."
    assert first_user_message(codex_subagent) is None


def test_copies_are_named_after_their_app() -> None:
    from pathlib import Path

    name = copy_name(App.CODEX, "01a2/6bf8")
    assert name == "codex_01a2_6bf8.jsonl"
    assert copied_by(Path(name)) is App.CODEX
    assert copied_by(Path("register_1a2b3c4d.jsonl")) is None
