from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from core import config

from .default import default_heart_rate

Bounds = Sequence[Tuple[int, int]]


def resample_by_index(values: np.ndarray, n: int) -> np.ndarray:
    old = np.linspace(1, len(values), len(values))
    return np.interp(np.linspace(1, len(values), n), old, np.asarray(values, float))


def waveform_reference(ppg: np.ndarray, bounds: Bounds) -> List[float]:
    return [default_heart_rate(ppg[start:end]) for start, end in bounds]


def timed_waveform_reference(
    grid_times: np.ndarray, bounds: Bounds, ppg_times: np.ndarray, ppg: np.ndarray, length_s: float
) -> List[float]:
    fs = float((len(ppg_times) - 1) / (ppg_times[-1] - ppg_times[0]))
    result = []
    for start, _ in bounds:
        t0 = float(grid_times[start])
        inside = (ppg_times >= t0) & (ppg_times < t0 + length_s)
        result.append(default_heart_rate(ppg[inside], fs=fs) if inside.sum() >= 2 else float("nan"))
    return result


def in_reference_range(values: np.ndarray) -> bool:
    low, high = config.protocol()["heart_rate"]["reference_range_bpm"]
    values = np.atleast_1d(values)
    return bool(np.all(np.isfinite(values)) and values.min() >= low and values.max() <= high)
