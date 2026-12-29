from __future__ import annotations

from typing import Tuple

import numpy as np
import numpy.typing as npt
import scipy.signal

from core import config


def signal_quality(signal: npt.ArrayLike, minimum_samples: int) -> Tuple[float, float]:
    x = np.asarray(signal, float)
    if len(x) < minimum_samples or not np.isfinite(x).all():
        return float("nan"), float("nan")
    protocol = config.protocol()
    params = protocol["signal_quality"]
    sos = scipy.signal.butter(
        params["bandpass_order"],
        params["bandpass_hz"],
        btype="band",
        fs=float(protocol["sampling_rate_hz"]),
        output="sos",
    )
    y = scipy.signal.sosfiltfilt(sos, x)
    variance = float(np.var(y))
    if variance <= 0:
        return float("nan"), float("nan")
    z = (y - y.mean()) / float(np.sqrt(variance))
    return float(np.var(np.abs(y)) / variance), float(np.mean(z**4))
