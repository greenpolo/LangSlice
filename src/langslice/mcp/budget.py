"""What Antigravity needs of the MCP door: its picture budget and its smaller pictures.

Antigravity refuses a request whose inline images pass 25,165,824 bytes and never drops old ones,
so on that host pictures are smaller JPEGs and the door says how much of the budget it has sent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

ANTIGRAVITY_JPEG_QUALITY = 75
BUDGET_BYTES = 24 * 1024 * 1024
HOST_NAMES = frozenset({"antigravity", "agy"})


def is_antigravity(client_name: str) -> bool:
    """Whether an MCP ``clientInfo.name`` is Antigravity's (``agy``, ``antigravity-client``...)."""
    return any(part in HOST_NAMES for part in re.split(r"[^a-z0-9]+", client_name.lower()))


@dataclass
class PictureBudget:
    """The picture bytes this MCP session has sent, against :data:`BUDGET_BYTES`."""

    sent: int = 0

    def add(self, size: int) -> None:
        self.sent += size

    def line(self) -> str:
        """One short line: the share of the budget used."""
        return (
            f"Picture budget: {self.sent / 1048576:.1f} of {BUDGET_BYTES // 1048576} MB used "
            f"({self.sent * 100 // BUDGET_BYTES}%); pictures you open yourself count too."
        )
