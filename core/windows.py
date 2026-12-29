from __future__ import annotations

from typing import List, Tuple

from core import config


def grid_length_step(grid: str) -> Tuple[int, int]:
    length, step = config.protocol()["grids"][grid]
    return length, step


def window_bounds(grid: str, n_samples: int, capped: bool = True) -> List[Tuple[int, int]]:
    rate = config.protocol()["sampling_rate_hz"]
    length, step = (value * rate for value in grid_length_step(grid))
    stop = min(n_samples, config.protocol()["analysis_span_seconds"] * rate) if capped else n_samples
    return [(start, start + length) for start in range(0, stop - length + 1, step)]
