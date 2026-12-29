from __future__ import annotations

import numpy as np
import numpy.typing as npt
import scipy.signal
import scipy.sparse
import scipy.sparse.linalg

from core import config


def detrend(signal: npt.ArrayLike, smoothness: float) -> np.ndarray:
    x = np.asarray(signal, dtype=np.float64).reshape(-1)
    n = len(x)
    if n < 3:
        return np.asarray(x - np.mean(x), dtype=np.float64)
    diagonals = np.vstack((np.ones(n), -2 * np.ones(n), np.ones(n)))
    difference = scipy.sparse.spdiags(diagonals, (0, 1, 2), n - 2, n)
    identity = scipy.sparse.eye(n, format="csc")
    trend = scipy.sparse.linalg.spsolve(identity + smoothness**2 * difference.T @ difference, x)
    return np.asarray(x - trend, dtype=np.float64)


def postprocess(prediction: npt.ArrayLike, is_derivative: bool) -> np.ndarray:
    protocol = config.protocol()
    params, fs = protocol["postprocessing"], protocol["sampling_rate_hz"]
    x = np.asarray(prediction)
    out = detrend(np.cumsum(x) if is_derivative else x, params["detrend_smoothness"])
    if len(out) >= 9:
        low, high = params["bandpass_hz"]
        b, a = scipy.signal.butter(params["bandpass_order"], (low / (fs / 2), high / (fs / 2)), btype="bandpass")
        try:
            out = np.asarray(scipy.signal.filtfilt(b, a, out), dtype=np.float64)
        except ValueError:  # shorter than the padding of filtfilt
            pass
    return out
