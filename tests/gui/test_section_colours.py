"""The window draws a colour file in its own colours, never each channel stretched on its own."""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from langslice.core.sections.channels import colour_page
from langslice.core.workspace import Workspace

RGB = ("red", "green", "blue")


@dataclass(frozen=True)
class Settings:
    channel_names: tuple[str, ...] | None


@dataclass(frozen=True)
class Read:
    """What colour_page reads of a workspace: the host's channel names and a section's."""

    settings: Settings
    names: tuple[str, ...]

    def section_channels(self, _section_id: str) -> tuple[tuple[str, ...], list[object]]:
        return self.names, []


def read(names: tuple[str, ...], listed: tuple[str, ...] | None = None) -> Workspace:
    return cast("Workspace", Read(Settings(listed), names))


def test_a_colour_files_red_green_and_blue_are_drawn_as_the_file() -> None:
    assert colour_page(read(RGB), "s1", RGB)
    assert colour_page(read(RGB), "s1", ("blue", "red", "green"))


def test_part_of_a_colour_file_or_pages_named_red_green_blue_are_channels() -> None:
    assert not colour_page(read(RGB), "s1", ("red", "green"))
    assert not colour_page(read(RGB, listed=RGB), "s1", RGB)
    assert not colour_page(read(("ch1", "ch2", "ch3")), "s1", ("ch1", "ch2", "ch3"))
