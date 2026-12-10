"""A plugin tool that saves a picture at once and returns it with another:
what ``tests/library/test_pictures.py`` runs through the tool door."""

from __future__ import annotations

from langslice.plugin_api import ToolContext, ToolResult, ToolSpec


def show_overlays(sections: list[str]) -> dict[str, object]:
    """Save the first section's overlay at once and return it with the others'.

    Args:
        sections: Filenames of the sections to draw.
    """
    ...


def _show(ctx: ToolContext, sections: list[str]) -> ToolResult:
    first = ctx.pictures.show(ctx.section(sections[0]).overlay(), caption="shown early")[0]
    aside = ctx.pictures.show(ctx.section(sections[0]).overlay(), caption="kept aside")[0]
    others = [
        ctx.pictures.caption(ctx.section(name).overlay(), "returned") for name in sections[1:]
    ]
    reply = {"early": first.number, "early_path": str(first.path), "aside": aside.number}
    return ToolResult(reply, [first, *others])


def tools() -> list[ToolSpec]:
    """The plugin's one tool."""
    return [
        ToolSpec(
            "show_overlays", show_overlays, _show, kind="read", group="Linear", task="transform"
        )
    ]
