"""The window learns what the agent does from its transcript: each of its own
calls (a script run, a wait, a picture opened) with the words the agent gave
it, and when it ends; a background command ends with its notice."""

from __future__ import annotations

import json
from pathlib import Path

from langslice.gui.watch.doing import agent_doing, engine_doing, gerund
from langslice.gui.watch.transcripts import TranscriptWords


def test_a_command_description_reads_as_what_is_going_on() -> None:
    assert gerund("Run batched angle search in background") == (
        "Running batched angle search in background"
    )
    assert gerund("Rerun depth search") == "Rerunning depth search"
    assert gerund("Wait for Elastix pictures") == "Waiting for Elastix pictures"
    assert gerund("Per-hemisphere fits") == "Per-hemisphere fits"
    assert gerund("Open the job") == "Opening the job"
    assert gerund("Edit the script") == "Editing the script"
    assert gerund("Stop the search") == "Stopping the search"


def test_calls_are_sorted_into_what_the_window_animates() -> None:
    script = (
        "cat > scripts/a.py <<'EOF'\nwhile True: pass\nEOF\n./env/Scripts/python.exe scripts/a.py"
    )
    assert agent_doing("Bash", "", "", script).activity == "script"
    assert agent_doing("Bash", "", "", "until grep -q done log; do sleep 30; done").activity == (
        "waiting"
    )
    assert agent_doing("Read", "", "C:/b/views/000037_look_sheet/view.jpg", "").activity == (
        "looking"
    )
    assert agent_doing("Write", "", "C:/a/scripts/fit.py", "").title == "Writing a script"
    assert engine_doing("FireantsSyNRegistration").activity == "warp"
    assert engine_doing("deepslice").title == "Placing sections with DeepSlice"


def _line(record: dict[str, object]) -> str:
    return json.dumps(record, separators=(",", ":")) + "\n"


def test_the_agents_own_calls_and_their_ends_are_read(tmp_path: Path) -> None:
    job = tmp_path / "brain"
    (job / "logs").mkdir(parents=True)
    (job / "logs" / "events.jsonl").write_text(
        _line({"kind": "open", "at": "2026-12-13T10:00:00+00:00"}), encoding="utf-8"
    )
    projects = tmp_path / "projects" / "p"
    projects.mkdir(parents=True)
    stamp = "2026-12-13T10:00:05.000Z"
    lines = [
        _line(
            {
                "type": "assistant",
                "timestamp": stamp,
                "message": {
                    "model": "claude-opus-5-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t0",
                            "name": "mcp__langslice__start_job",
                            "input": {"image_folder": str(job)},
                        }
                    ],
                },
            }
        ),
        _line(
            {
                "type": "assistant",
                "timestamp": stamp,
                "message": {
                    "model": "claude-opus-5-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {
                                "command": "python scripts/search.py",
                                "description": "Run the depth search",
                                "run_in_background": True,
                            },
                        }
                    ],
                },
            }
        ),
        _line(
            {
                "type": "user",
                "timestamp": stamp,
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "Command running in background with ID: b1",
                        }
                    ]
                },
            }
        ),
        _line(
            {
                "type": "attachment",
                "timestamp": stamp,
                "attachment": {
                    "type": "queued_command",
                    "prompt": "<task-notification>\n<tool-use-id>t1"
                    "</tool-use-id>\n<status>completed</status>\n</task-notification>",
                },
            }
        ),
    ]
    (projects / "session.jsonl").write_text("".join(lines), encoding="utf-8")
    words = TranscriptWords(tmp_path / "projects", clock=lambda: 100.0)
    records = words.read(job, None, until=2e9)
    calls = [r for r in records if r["kind"] == "agent_call"]
    ends = [r for r in records if r["kind"] == "agent_call_end"]
    assert [c["words"] for c in calls] == ["Run the depth search"] and calls[0]["background"]
    assert [(e["id"], e["background"], e["failed"]) for e in ends] == [
        ("t1", True, False),
        ("t1", False, False),
    ]


def test_a_script_run_is_read_as_a_note(tmp_path: Path) -> None:
    from langslice.gui.watch.jobs import JobWatcher
    from langslice.job.folder.events import CliCall
    from langslice.job.folder.layout import JobLayout

    job = tmp_path / "brain"
    (job / "logs").mkdir(parents=True)
    call = CliCall(door="cli", tool="python", args=("a.py",), outcome={"exit": 1, "seconds": 2.5})
    JobLayout(job).log(call)
    watcher = JobWatcher(job)
    watcher.poll(force=True)
    notes = [item for item in watcher.items if item.get("error")]
    assert [item["text"] for item in notes] == ["A script failed (exit 1, 2.5 s)"]
