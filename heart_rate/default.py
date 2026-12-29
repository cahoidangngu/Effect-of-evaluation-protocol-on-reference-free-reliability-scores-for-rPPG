from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt
import scipy.signal

from core import config

MINIMUM_SAMPLES = 9
FLAT_STD = 1e-10


def default_heart_rate(signal: npt.ArrayLike, fs: Optional[float] = None) -> float:
    protocol = config.protocol()
    params = protocol["heart_rate"]["default"]
    fs = protocol["sampling_rate_hz"] if fs is None else fs
    low, high = params["band_hz"]
    x = np.asarray(signal, dtype=float)
    if len(x) < MINIMUM_SAMPLES or not np.isfinite(x).all() or np.std(x) < FLAT_STD:
        return float("nan")
    centred = x - np.mean(x)
    windowed = centred * np.hamming(len(centred))
    freqs, power = scipy.signal.periodogram(windowed, fs=fs, nfft=params["nfft"], detrend=False)
    in_band = np.where((freqs >= low) & (freqs <= high))[0]
    if not len(in_band):
        return float("nan")
    peak = int(in_band[int(np.argmax(power[in_band]))])
    if 0 < peak < len(power) - 1:
        a, b, c = float(power[peak - 1]), float(power[peak]), float(power[peak + 1])
        denominator = 2.0 * (a - 2.0 * b + c)
        if abs(denominator) > 1e-12:
            delta = (a - c) / denominator
            return float((freqs[peak] + delta * float(freqs[1] - freqs[0])) * 60.0)
    return float(freqs[peak] * 60.0)
