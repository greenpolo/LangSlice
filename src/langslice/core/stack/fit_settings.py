"""The few settings a deformable fit exposes, and what each named level means."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal, cast, get_args

Engine = Literal["fireants", "elastix"]
Detail = Literal["coarse", "standard", "fine"]
AtlasImage = str
SectionImage = Literal["stain", "lines"]
Metric = Literal["local_correlation", "mutual_information", "mean_squares"]
StainMetric = Literal["local_correlation", "mutual_information"]
Labels = Literal["none", "model"]
Method = Literal["syn", "greedy"]


DEFAULT_SMOOTHNESS_UM = 80.0
TOTAL_SIGMA_FRACTION = 0.25
SMOOTHNESS_BOUNDS_UM = (5.0, 2000.0)


@dataclass(frozen=True)
class DetailLevel:
    """Working resolution (*working_um* times the brain scale, not below pixel size) and effort."""

    working_um: float
    iterations: tuple[int, ...]


DETAIL: dict[str, DetailLevel] = {
    "coarse": DetailLevel(working_um=40.0, iterations=(80, 50, 25)),
    "standard": DetailLevel(working_um=20.0, iterations=(100, 70, 50, 25)),
    "fine": DetailLevel(working_um=10.0, iterations=(100, 70, 50, 25, 10)),
}

ELASTIX_STAIN_METRIC: Metric = "mutual_information"

DEFAULT_NEIGHBOURHOOD_UM = 300.0


@dataclass(frozen=True)
class FitSettings:
    """One candidate's choices.

    ``exclude`` names regions (BrainGlobe acronyms or ids) left out of the fit
    with all their descendants; an entry may name one side only
    (``"<acronym>:left"``), as may a ``structures`` entry.

    A fit is made of the section's stain image with no label channels
    (``section_image`` ``stain``, ``labels`` ``none``); a record that traced
    borders with an image model keeps its ``lines`` and ``model``. ``method``
    is the FireANTs registration: ``syn`` (two half-warps meeting in the
    middle, inverse-consistent) or ``greedy`` (one forward warp, faster and
    lighter on the GPU).
    """

    engine: Engine = "fireants"
    smoothness_um: float = DEFAULT_SMOOTHNESS_UM
    detail: Detail = "standard"
    atlas_image: AtlasImage = "nissl"
    section_image: SectionImage = "stain"
    exclude: tuple[str | int, ...] = field(default_factory=tuple)
    labels: Labels = "none"
    structures: tuple[str | int, ...] = field(default_factory=tuple)
    neighbourhood_um: float = DEFAULT_NEIGHBOURHOOD_UM
    stain_metric: StainMetric = "mutual_information"
    stain_edges: bool = True
    method: Method = "syn"

    def __post_init__(self) -> None:
        if not (
            isinstance(self.smoothness_um, (int, float))
            and SMOOTHNESS_BOUNDS_UM[0] <= self.smoothness_um <= SMOOTHNESS_BOUNDS_UM[1]
        ):
            raise ValueError(
                "smoothness_um must be a number of micrometres between "
                f"{SMOOTHNESS_BOUNDS_UM[0]:g} and {SMOOTHNESS_BOUNDS_UM[1]:g}"
            )
        for name, kind in (
            ("engine", Engine),
            ("detail", Detail),
            ("section_image", SectionImage),
            ("labels", Labels),
            ("stain_metric", StainMetric),
            ("method", Method),
        ):
            value = getattr(self, name)
            if value not in get_args(kind):
                raise ValueError(f"{name} must be one of {get_args(kind)}, got {value!r}")
        if not isinstance(self.atlas_image, str) or not self.atlas_image:
            raise ValueError(f"atlas_image must name an atlas image, got {self.atlas_image!r}")
        if not (self.neighbourhood_um >= 0 and self.neighbourhood_um < 5000):
            raise ValueError("neighbourhood_um must be a non-negative width below 5 mm")
        for name in ("exclude", "structures"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @property
    def metric(self) -> Metric:
        """The similarity metric this setting fits with (:func:`metric_for`)."""
        return metric_for(self.section_image, engine=self.engine, stain_metric=self.stain_metric)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for name in ("exclude", "structures"):
            result[name] = list(getattr(self, name))
        return result

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> FitSettings:
        """Rebuild from :meth:`to_dict` output; ``ValueError`` naming any unknown key."""
        data = dict(value)
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise ValueError(f"Unknown fit setting key(s) {unknown}")
        for name in ("exclude", "structures"):
            data[name] = tuple(data.get(name, ()))
        return cls(**cast(dict[str, Any], data))


def metric_for(
    section_image: str,
    *,
    engine: str = "fireants",
    stain_metric: str = "mutual_information",
) -> Metric:
    """The similarity metric of a stain fit, by engine and stain metric."""
    if section_image != "stain":
        raise ValueError(f"Only the section's stain image is fitted, not {section_image!r}")
    if stain_metric == "mutual_information":
        return "mutual_information"
    return "local_correlation" if engine == "fireants" else ELASTIX_STAIN_METRIC
