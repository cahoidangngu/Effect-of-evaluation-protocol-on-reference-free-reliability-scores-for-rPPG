from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import numpy.typing as npt
import scipy.signal

from core import config


def _settings(name: str) -> tuple:
    protocol = config.protocol()
    return protocol["heart_rate"].get(name, {}), protocol["sampling_rate_hz"]


def uninterpolated_peak(signal: npt.ArrayLike) -> float:
    params, fs = _settings("uninterpolated_peak")
    low, high = params["band_hz"]
    x = np.expand_dims(signal, 0)
    nfft = 1 if x.shape[1] == 0 else 2 ** (x.shape[1] - 1).bit_length()
    freqs, power = scipy.signal.periodogram(x, fs=fs, nfft=nfft, detrend=False)
    in_band = np.argwhere((freqs >= low) & (freqs <= high))
    return float(np.take(np.take(freqs, in_band), np.argmax(np.take(power, in_band), 0))[0] * 60)


def unconstrained_peaks(signal: npt.ArrayLike) -> float:
    _, fs = _settings("unconstrained_peaks")
    peaks, _ = scipy.signal.find_peaks(signal)
    if len(peaks) < 2:
        return float("nan")
    return float(60 / (np.mean(np.diff(peaks)) / fs))


def welch_peak(signal: npt.ArrayLike) -> float:
    params, fs = _settings("welch_peak")
    low, high = params["band_hz"]
    x = np.asarray(signal, np.float32).reshape(1, -1)
    n = x.shape[1]
    if n < params["segment_samples"]:
        segment, overlap = n, int(params["short_overlap_fraction"] * n)
    else:
        segment, overlap = params["segment_samples"], params["overlap_samples"]
    freqs, power = scipy.signal.welch(x, nperseg=segment, noverlap=overlap, fs=fs, nfft=params["nfft"])
    freqs, power = freqs.astype(np.float32), power.astype(np.float32)
    band = np.argwhere((freqs > low) & (freqs < high)).flatten()
    return float((60 * freqs[band])[np.argmax(power[:, band], axis=1).squeeze()])


def elgendi_peaks(signal: npt.ArrayLike) -> float:
    import neurokit2

    _, fs = _settings("elgendi_peaks")
    try:
        found = neurokit2.ppg_findpeaks(np.asarray(signal, float).copy(), sampling_rate=fs, method="elgendi")
    except IndexError:
        return float("nan")
    peaks = np.asarray(found["PPG_Peaks"])
    if len(peaks) < 2:
        return float("nan")
    return float(60 / (np.mean(np.diff(peaks)) / fs))


def after_babac(signal: npt.ArrayLike) -> float:
    params, fs = _settings("after_babac")
    low, high = params["band_hz"]
    v = np.asarray(signal, dtype=np.float64)
    magnitude = np.abs(np.fft.rfft(v - v.mean(), n=len(v)))
    freqs = np.fft.rfftfreq(len(v), 1.0 / fs)
    band = np.where((freqs >= low) & (freqs <= high))[0]
    return float(freqs[band[np.argmax(magnitude[band])]] * 60.0)


def after_arevalillo(signal: npt.ArrayLike) -> float:
    params, fs = _settings("after_arevalillo")
    low, high = params["band_hz"]
    x = np.asarray(signal) - np.mean(signal)
    freqs, power = scipy.signal.periodogram(x * np.hanning(len(x)), fs=fs, nfft=params["nfft"], detrend=False)
    band = np.where((freqs >= low) & (freqs <= high))[0]
    k = band[np.argmax(power[band])]
    if 0 < k < len(power) - 1:
        a, b, c = power[k - 1], power[k], power[k + 1]
        denominator = a - 2 * b + c
        if abs(denominator) > 1e-12:
            return float((freqs[k] + 0.5 * (a - c) / denominator * (freqs[1] - freqs[0])) * 60)
    return float(freqs[k] * 60)


READOUTS: Dict[str, Callable[[np.ndarray], float]] = {
    "uninterpolated_peak": uninterpolated_peak,
    "welch_peak": welch_peak,
    "unconstrained_peaks": unconstrained_peaks,
    "elgendi_peaks": elgendi_peaks,
}
# grids whose estimate is not read with the default readout
GRID_READOUTS: Dict[str, Callable[[np.ndarray], float]] = {
    "after_babac": after_babac,
    "after_arevalillo": after_arevalillo,
}
