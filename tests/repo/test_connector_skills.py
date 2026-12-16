"""Each connector's ``register-brain`` skill is written from the one source
(``packaging/connector_skills.py``): a file edited by hand, or a source edited
without rewriting the files, fails here."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_every_host_skill_is_its_source_filled_in() -> None:
    spec = importlib.util.spec_from_file_location(
        "connector_skills", ROOT / "packaging" / "connector_skills.py"
    )
    assert spec is not None and spec.loader is not None
    skills = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(skills)
    hosts = {path.name for path in (ROOT / "connectors").iterdir() if path.is_dir()}
    assert set(skills.HOSTS) == hosts
    stale = [
        host
        for host in skills.HOSTS
        if skills.skill_path(host).read_text(encoding="utf-8") != skills.render(host)
    ]
    assert not stale, (
        f"connectors/{{{','.join(stale)}}}/skills/register-brain/SKILL.md differ from "
        "connectors/register-brain.SKILL.md.in: run `python packaging/connector_skills.py`."
    )


def test_the_antigravity_agent_names_only_tools_antigravity_has() -> None:
    """Antigravity refuses to start an agent that lists a tool it no longer has: its file tools
    were renamed, and the register agent kept the old names (dogfood finding F0028)."""
    from pathlib import Path

    text = (
        Path(__file__).resolve().parents[2]
        / "connectors"
        / "antigravity"
        / "agents"
        / "register.md"
    ).read_text(encoding="utf-8")
    header = text.split("---")[1]
    listed = [line.strip()[2:] for line in header.splitlines() if line.strip().startswith("- ")]
    assert listed and set(listed) <= {
        "run_command",
        "read_file",
        "write_file",
        "edit_file",
        "search_web",
        "send_message",
    }
