"""Name the torch device an engine runs on in LangSlice's process."""

from __future__ import annotations

from typing import Any

from langslice.runtime import executor
from langslice.runtime.slots import gpu_slots, on_gpu

__all__ = [
    "AUTO",
    "CPU",
    "FIRST_GPU",
    "GPU",
    "on_gpu",
    "fits_on_gpu",
    "parallel_fits",
    "resolve_device",
    "torch_device",
]

AUTO = "auto"
GPU = "cuda"
FIRST_GPU = "cuda:0"
CPU = "cpu"


def _cuda_available() -> bool:
    """Say whether torch sees a GPU."""
    import torch

    return torch.cuda.is_available()


def resolve_device(option: str) -> str:
    """Resolve a device option (``auto``, ``cpu``, ``cuda`` or ``cuda:1``) to the device a run
    takes.

    ``cuda`` is ``cuda:0``, and so is ``auto`` when torch sees a GPU, else ``cpu``.
    """
    if option == AUTO:
        option = GPU if _cuda_available() else CPU
    if option == GPU:
        return FIRST_GPU
    return option


def torch_device(option: str) -> Any:
    """The ``torch.device`` of a device option (:func:`resolve_device`); ``RuntimeError`` for one
    torch here does not see."""
    import torch

    device = torch.device(resolve_device(option))
    if device.type == GPU and not (
        torch.cuda.is_available() and (device.index or 0) < torch.cuda.device_count()
    ):
        raise RuntimeError(f"Requested device {option!r} is not available")
    return device


def parallel_fits(device: str = AUTO) -> int:
    """How many sections an engine call fits together on threads: the GPU's slots on a GPU, each
    thread taking one, so one fit's CPU work runs while another's waits on the GPU; one at a time
    without a GPU, where a fit's own threads already take the cores.

    Where the engine service runs the fits, the GPU and its slots are the service's
    (:func:`langslice.runtime.executor.service_gpu`), and the calling process neither loads
    torch nor opens the GPU to count."""
    if not fits_on_gpu(device):
        return 1
    there = executor.service_gpu()
    return gpu_slots() if there is None else there.slots


def fits_on_gpu(device: str = AUTO) -> bool:
    """Whether a fit on *device* runs on a GPU: the engine service's where it runs the fits, else
    this process's."""
    there = executor.service_gpu()
    if there is None:
        return on_gpu(resolve_device(device))
    return there.seen if device == AUTO else on_gpu(device)
