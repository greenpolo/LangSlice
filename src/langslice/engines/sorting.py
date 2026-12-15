"""The sorting an engine's mixture is given: the spreads and brightnesses of its classes."""

from __future__ import annotations

from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Sorting:
    """The values a call sets for STalign's and emlddmm's pixel classes (None: the engine's own).

    Brightness runs from 0, black, to 1, white (STalign: slide 0, typical tissue 1). The spreads
    are the matching class's ``match_sd`` (``sigmaM``), the background's ``background_sd``
    (``sigmaB``) and the artifact's ``artifact_sd`` (``sigmaA``); the brightnesses are
    ``background_mean`` (``muB``) and ``artifact_mean`` (``muA``).
    """

    match_sd: float | None = None
    background_sd: float | None = None
    artifact_sd: float | None = None
    background_mean: float | None = None
    artifact_mean: float | None = None

    def given(self) -> dict[str, float]:
        """The values that are set, by their own names (as a call's record keeps them)."""
        return {
            field.name: value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }

    def keywords(self) -> dict[str, float]:
        """Return the engines' keywords for the values that are set."""
        return {
            KEYWORDS[field.name]: value
            for field in fields(self)
            if (value := getattr(self, field.name)) is not None
        }


KEYWORDS = {
    "match_sd": "sigmaM",
    "background_sd": "sigmaB",
    "artifact_sd": "sigmaA",
    "background_mean": "muB",
    "artifact_mean": "muA",
}
