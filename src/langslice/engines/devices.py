"""Name the torch device an engine runs on in LangSlice's process."""

from __future__ import annotations

import re
from typing import Any

from langslice.runtime.slots import gpu_slots, on_gpu

__all__ = [
    "AUTO",
    "CPU",
    "DEVICE_OPTION",
    "FIRST_GPU",
    "GPU",
    "cuda_available",
    "gpu_name",
    "on_gpu",
    "parallel_fits",
    "resolve_device",
    "torch_device",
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
    """Resolve a device option (``auto``, ``cpu``, ``cuda`` or ``cuda:1``) to the device a run
    takes.

    ``cuda`` is ``cuda:0``, and so is ``auto`` when torch sees a GPU, else ``cpu``.
    """
    if option == AUTO:
        option = GPU if cuda_available() else CPU
    if option == GPU:
        return FIRST_GPU
    return option


def torch_device(option: str) -> Any:
    """The ``torch.device`` of a device option (:func:`resolve_device`, or ``mps``) for a run in
    this process; ``RuntimeError`` for one torch here does not see."""
    import torch

    device = torch.device(resolve_device(option))
    available = True
    if device.type == GPU:
        available = torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
    elif device.type == "mps":
        available = torch.backends.mps.is_available()
    if not available:
        raise RuntimeError(f"Requested device {option!r} is not available")
    return device


def gpu_name(device: str) -> str | None:
    """Name the GPU a device runs on."""
    import torch

    if not on_gpu(device):
        return None
    return torch.cuda.get_device_name(torch.device(device))


def parallel_fits(device: str = AUTO) -> int:
    """How many sections an engine call fits together on threads: the GPU's slots on a GPU, each
    thread taking one, so one fit's CPU work runs while another's waits on the GPU; one at a time
    without a GPU, where a fit's own threads already take the cores."""
    return gpu_slots() if on_gpu(resolve_device(device)) else 1
