"""The torch device an engine runs on, and how many fits share it."""

from __future__ import annotations

from langslice.runtime import executor
from langslice.runtime.slots import gpu_slots, on_gpu

AUTO = "auto"
GPU = "cuda"
CPU = "cpu"


def resolve_device(option: str) -> str:
    """The device a run takes for *option* (``auto``, ``cpu``, ``cuda`` or ``cuda:1``): ``cuda``
    is ``cuda:0``, and so is ``auto`` when torch sees a GPU, else ``cpu``."""
    if option == AUTO:
        import torch

        option = GPU if torch.cuda.is_available() else CPU
    return f"{GPU}:0" if option == GPU else option


def fits_on_gpu(device: str = AUTO) -> bool:
    """Whether a fit on *device* runs on a GPU: the engine service's where it runs the fits, else
    this process's."""
    there = executor.service_gpu()
    if there is None:
        return on_gpu(resolve_device(device))
    return there.seen if device == AUTO else on_gpu(device)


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
