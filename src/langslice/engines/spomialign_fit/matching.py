"""Match two images with RoMa as SPOmiAlign does, in LangSlice's process."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image

from langslice.engines.devices import resolve_device

if TYPE_CHECKING:
    import torch


H, W = 864, 1152
COARSE_RES = 560
EDGE_SIGMA = 2.0
EDGE_DECAY = 5.0
EDGE_POWER = 1.2
OFF_EDGE_WEIGHT = 0.1
NMS_KERNEL = 3
NMS_FLOOR = 1e-6
GPU_DEVICE = "cuda"
WEIGHTS = {
    "roma_outdoor.pth": "https://github.com/Parskatt/storage/releases/"
    "download/roma/roma_outdoor.pth",
    "dinov2_vitl14_pretrain.pth": "https://dl.fbaipublicfiles.com/dinov2/"
    "dinov2_vitl14/dinov2_vitl14_pretrain.pth",
}
LOCAL_CORR_WARNING = "Local correlation is not supported"


class Matcher(Protocol):
    """RoMa's dense matcher, as this module calls it."""

    def match(
        self,
        atlas: Image.Image,
        section: Image.Image,
        /,
        *,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Match every pixel of one image pair (RoMa's ``match``, *atlas* as image A, *section* as
        B, RGB).

        Returns ``(warp, certainty)``: ``warp`` ``(1, H, 2 W, 4)`` both directions' matches in
        normalized coordinates (the left half A to B, the right half B to A) and each match's
        ``certainty`` ``(1, H, 2 W)``.
        """
        ...


def weights_missing() -> list[str]:
    """The names (keys of :data:`WEIGHTS`) of RoMa's weight files missing from torch's hub cache
    (``<hub>/checkpoints``).
    """
    import torch

    checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    return [name for name in WEIGHTS if not (checkpoints / name).exists()]


def torch_device(option: str) -> torch.device:
    """The torch device a call runs on, as SPOmiAlign resolves it: ``auto`` (the first GPU when
    torch sees one, else the CPU), ``cpu``, ``cuda``, a numbered GPU or ``mps``; ``RuntimeError`` if
    not available.
    """
    import torch

    device = torch.device(resolve_device(option))
    available = True
    if device.type == GPU_DEVICE:
        index = device.index or 0
        available = torch.cuda.is_available()
        available = available and index < torch.cuda.device_count()
    elif device.type == "mps":
        available = torch.backends.mps.is_available()
    if not available:
        raise RuntimeError(f"Requested device {option!r} is not available")
    return device


def load_matcher(device: torch.device) -> Matcher:
    """RoMa outdoor as SPOmiAlign builds it (coarse resolution 560, upsampled to 1152 x 864, plain
    torch local correlation), its weights loaded from torch's hub cache, downloaded there on first
    use.
    """
    import romatch

    roma_outdoor = cast("Callable[..., Matcher]", romatch.roma_outdoor)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=LOCAL_CORR_WARNING)
        return roma_outdoor(
            device=device,
            coarse_res=COARSE_RES,
            upsample_res=(H, W),
            use_custom_corr=False,
        )


def ranked_matches(
    model: Matcher,
    device: torch.device,
    target: npt.NDArray[np.uint8],
    source: npt.NDArray[np.uint8],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Every match of the pair, most confident first by its edge-weighted certainty: the atlas ends
    and the section ends, each ``(n, 2)`` px of the grid (corner based); *target* and *source* are
    uint8 RGB on one canvas.
    """
    import torch

    section = Image.fromarray(source).convert("RGB")
    warp, certainty = model.match(Image.fromarray(target).convert("RGB"), section, device=device)
    edge = edge_weight(section, device)
    if certainty.dim() == 3:
        certainty = certainty.squeeze(0)

    edge_both = torch.cat((torch.zeros_like(edge), edge), dim=1)
    weighted = certainty * (edge_both * (1.0 - OFF_EDGE_WEIGHT) + OFF_EDGE_WEIGHT)
    weighted[:, :W] = 0
    suppressed = grid_suppression(weighted)

    _, order = torch.sort(suppressed.reshape(-1), descending=True)
    ends = warp.reshape(-1, 4)[order]
    atlas_grid = _grid_px(ends[:, :2])
    section_grid = _grid_px(ends[:, 2:])
    return (
        atlas_grid.cpu().numpy().astype(np.float64),
        section_grid.cpu().numpy().astype(np.float64),
    )


def _grid_px(normalized: torch.Tensor) -> torch.Tensor:
    """Take RoMa's normalized coordinates (-1 to 1) to px of the grid."""
    import torch

    x = W / 2 * (normalized[..., 0] + 1)
    y = H / 2 * (normalized[..., 1] + 1)
    return torch.stack((x, y), dim=-1)


def edge_weight(section: Image.Image, device: torch.device) -> torch.Tensor:
    """The section's edges on the grid as SPOmiAlign weights matches ``(H, W)``: 1.0 on an edge,
    else 0.0 (the luminance band-passed in the Fourier domain, normalized, raised to
    :data:`EDGE_POWER`, binarised by Otsu's threshold).
    """
    import torch

    resized = np.asarray(section.resize((W, H)))
    rgb = (torch.tensor(resized) / 255.0).permute(2, 0, 1).unsqueeze(0)
    rgb = rgb.to(device)
    grey = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
    column = grey.unsqueeze(1)
    spectrum = torch.fft.fftshift(torch.fft.fft2(column))

    y = torch.arange(H, device=device) - H // 2
    x = torch.arange(W, device=device) - W // 2
    rows, cols = torch.meshgrid(y, x, indexing="ij")
    distance_sq = cols**2 + rows**2
    short = min(H, W)
    sigma = EDGE_SIGMA * short / 100.0
    high_pass = 1.0 - torch.exp(-distance_sq / (2 * (sigma**2) + 1e-6))
    low_pass = torch.exp(-torch.sqrt(distance_sq) / (EDGE_DECAY * short + 1e-6))
    band = high_pass * low_pass
    filtered = torch.fft.ifft2(torch.fft.ifftshift(spectrum * band)).real

    edges = torch.abs(filtered.squeeze())
    edges = (edges - edges.min()) / (edges.max() - edges.min() + 1e-8)
    levels = (torch.pow(edges, EDGE_POWER).cpu().numpy() * 255).astype(np.uint8)
    _, binary = cv2.threshold(levels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edge_map = torch.from_numpy(binary)
    return edge_map.float().to(device) / 255.0


def grid_suppression(certainty: torch.Tensor) -> torch.Tensor:
    """Keep each certainty that is the largest of its 3 x 3 window."""
    import torch

    batch = certainty.unsqueeze(0).unsqueeze(0)
    window_max = torch.nn.functional.max_pool2d(
        batch, kernel_size=NMS_KERNEL, stride=1, padding=NMS_KERNEL // 2
    )
    peak = (batch == window_max) & (batch > NMS_FLOOR)
    return (batch * peak).squeeze()
