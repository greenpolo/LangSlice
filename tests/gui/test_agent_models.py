"""The Agents step offers each agent program's models: asked of the program when it is
installed, the ones it offered at release when it is not or cannot answer."""

from __future__ import annotations

import json
import subprocess
from typing import Any

from langslice.gui.forms.models import CODEX_MODELS, programs

CODEX_CATALOG = {
    "models": [
        {
            "slug": "gpt-new",
            "display_name": "GPT-New",
            "visibility": "list",
            "supported_reasoning_levels": [{"effort": "low"}, {"effort": "high"}],
        },
        {"slug": "gpt-hidden", "display_name": "Hidden", "visibility": "hide"},
    ]
}
AGY_MODELS = "Fetching available models...\ngemini-x-high\tGemini X (High)\n"


def _run(command: list[str], **_options: Any) -> subprocess.CompletedProcess[str]:
    if command[0].endswith("codex"):
        return subprocess.CompletedProcess(command, 0, json.dumps(CODEX_CATALOG), "")
    return subprocess.CompletedProcess(command, 0, AGY_MODELS, "")


def test_an_installed_program_lists_its_own_models() -> None:
    found = {p.name: p for p in programs(which=lambda name: f"/bin/{name}", run=_run)}
    codex = found["codex"]
    assert codex.found and codex.listed
    assert [(m.name, m.label, m.efforts) for m in codex.models] == [
        ("gpt-new", "GPT-New", ("low", "high"))
    ]
    agy = found["antigravity"]
    assert [(m.name, m.label, m.efforts) for m in agy.models] == [
        ("gemini-x-high", "Gemini X (High)", ())
    ]
    assert [m.name for m in found["claude-code"].models] == ["opus", "sonnet", "fable", "haiku"]


def test_a_program_not_installed_or_failing_offers_its_release_models() -> None:
    def failing(command: list[str], **_options: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(command, 1.0)

    missing = {p.name: p for p in programs(which=lambda _name: None, run=_run)}
    assert not any(p.found for p in missing.values())
    assert missing["codex"].models == CODEX_MODELS and not missing["codex"].listed
    broken = {p.name: p for p in programs(which=lambda name: f"/bin/{name}", run=failing)}
    assert broken["codex"].found and broken["codex"].models == CODEX_MODELS
