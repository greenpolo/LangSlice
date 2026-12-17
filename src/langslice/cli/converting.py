"""Slide conversion progress on the command line."""

from __future__ import annotations

import sys
from pathlib import Path

from langslice.job.converting import Converting


class ConvertingLines:
    """Conversion progress as stderr lines: one when a scene starts, one each quarter of it."""

    def __init__(self) -> None:
        self.said: tuple[str, str, int] | None = None

    def __call__(self, heard: Converting) -> None:
        step = (Path(heard.source).name, heard.scene, int(heard.fraction * 4))
        if step == self.said:
            return
        self.said = step
        print(
            f"[convert] {step[0]} {heard.scene}: {round(heard.fraction * 100)}%",
            file=sys.stderr,
            flush=True,
        )
