"""Run a descent's steps on a GPU as one CUDA graph, so Python launches each step's kernels once.

A step of a stack search or an LDDMM fit is a hundred or more small kernels; launched one by
one from Python they take longer than the GPU takes to run them. A graph captured from one
step replays them all at once.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

import torch

from langslice.runtime.slots import capturing_graph, release_cached_gpu_memory

__all__ = ["GRAPHING", "run_steps"]


@dataclass(frozen=True)
class _Graphing:
    """A graphed descent runs *warmup_steps* eagerly, then replays one CUDA graph per step; a
    script's own loss never graphs.
    """

    warmup_steps: int = 3


GRAPHING = _Graphing()


def run_steps(
    step: Callable[[], None],
    count: int,
    device: torch.device,
    graphed: bool,
    before: Callable[[int], None],
) -> None:
    """Run *step* *count* times, ``before(k)`` ahead of step ``k``, graphed when asked.

    A graphed run first hands the last run's graph memory back, so its warm-up does not stack
    on it, and warms up and captures on its thread's one side stream: cuBLAS keeps a workspace for
    every stream it has run on, so a new stream per run held 64 MB more each time, up to 2 GB,
    and fits on several threads each capture on their own stream (torch's default capture stream
    is one for the process).
    """
    if device.type != "cuda" or not graphed:
        for k in range(count):
            before(k)
            step()
        return
    release_cached_gpu_memory()
    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    side.wait_stream(main)
    warmup = min(count, GRAPHING.warmup_steps)
    with torch.cuda.stream(side):
        for k in range(warmup):
            before(k)
            step()
    main.wait_stream(side)
    if count <= warmup:
        return
    graph = torch.cuda.CUDAGraph()
    with capturing_graph(), torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
        step()
    for k in range(warmup, count):
        before(k)
        graph.replay()


class _SideStreams(threading.local):
    """Each thread's side stream per device."""

    def __init__(self) -> None:
        self.made: dict[torch.device, torch.cuda.Stream] = {}


_SIDE_STREAMS = _SideStreams()


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    """This thread's side stream on *device*, made once."""
    made = _SIDE_STREAMS.made
    if device not in made:
        made[device] = torch.cuda.Stream(device)
    return made[device]
