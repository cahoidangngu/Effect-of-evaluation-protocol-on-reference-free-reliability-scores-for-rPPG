from __future__ import annotations

import sys
from functools import lru_cache
from typing import Callable

import numpy as np
import numpy.typing as npt

from core import config


@lru_cache(maxsize=None)
def _toolbox_snr() -> Callable[..., float]:
    if str(config.TOOLBOX_DIR) not in sys.path:
        sys.path.insert(0, str(config.TOOLBOX_DIR))
    from evaluation.post_process import _calculate_SNR

    return _calculate_SNR


def snr_db(signal: npt.ArrayLike, heart_rate_bpm: float) -> float:
    if not np.isfinite(heart_rate_bpm):
        return float("nan")
    fs = float(config.protocol()["sampling_rate_hz"])
    return float(_toolbox_snr()(signal, float(heart_rate_bpm), fs=fs))
