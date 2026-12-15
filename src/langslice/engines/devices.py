"""Name the torch device an engine runs on in LangSlice's process."""

from __future__ import annotations

import re

from langslice.runtime.slots import on_gpu

__all__ = [
    "AUTO",
    "CPU",
    "DEVICE_OPTION",
    "FIRST_GPU",
    "GPU",
    "cuda_available",
    "gpu_name",
    "on_gpu",
    "resolve_device",
]

AUTO = "auto"
GPU = "cuda"
FIRST_GPU = "cuda:0"
CPU = "cpu"
DEVICE_OPTION = re.compile(r"auto|cpu|cuda(:\d+)?")


def cuda_available() -> bool:
    """Say whether torch sees a GPU."""
    import torch

    return torch.cuda.is_available()


def resolve_device(option: str) -> str:
    """Resolve a device option (``auto``, ``cpu``, ``cuda``, ``cuda:1`` or ``mps``) to the device a
    run takes; ``RuntimeError`` for one torch does not see.

    ``cuda`` is ``cuda:0``, and so is ``auto`` when torch sees a GPU, else ``cpu``.
    """
    import torch

    if option == AUTO:
        option = GPU if cuda_available() else CPU
    if option == GPU:
        option = FIRST_GPU
    device = torch.device(option)
    available = True
    if device.type == GPU:
        available = torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
    elif device.type == "mps":
        available = torch.backends.mps.is_available()
    if not available:
        raise RuntimeError(f"Requested device {option!r} is not available")
    return option


def gpu_name(device: str) -> str | None:
    """Name the GPU a device runs on."""
    import torch

    if not on_gpu(device):
        return None
    return torch.cuda.get_device_name(torch.device(device))
