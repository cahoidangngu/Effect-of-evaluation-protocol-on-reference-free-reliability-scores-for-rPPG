from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import numpy.typing as npt
import scipy.signal

from core import config

FALLBACK_BPM = 72.0  # used when a window has no usable spectrum
FALLBACK_HZ = 1.2

FEATURE_NAMES = [
    "half_gap",
    "third_spread",
    "vs_full",
    "if_drift",
    "peak_concentration",
    "spec_entropy",
    "residual_energy",
    "snr_free",
    "band_power_ratio",
    "peak_prominence",
    "hr_jump",
    "hr_jump2",
    "hr_dev_med",
    "hr_local_sd",
]


def _spectrum(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    low, high = config.protocol()["features"]["band_hz"]
    freqs = np.fft.rfftfreq(len(x), 1.0 / fs)
    magnitude = np.abs(np.fft.rfft(x - np.mean(x)))
    return freqs, magnitude, (freqs >= low) & (freqs <= high)


def _dominant_bpm(x: np.ndarray, fs: float) -> float:
    if len(x) < 15 or np.std(x) < 1e-8:
        return FALLBACK_BPM
    freqs, magnitude, band = _spectrum(x, fs)
    if not band.any() or magnitude[band].sum() <= 0:
        return FALLBACK_BPM
    return float(freqs[band][np.argmax(magnitude[band])]) * 60.0


def _multiscale(x: np.ndarray, fs: float) -> Dict[str, float]:
    n = len(x)
    full = _dominant_bpm(x, fs)
    first, second = _dominant_bpm(x[: n // 2], fs), _dominant_bpm(x[n // 2 :], fs)
    t1, t2 = n // 3, 2 * n // 3
    thirds = [_dominant_bpm(x[:t1], fs), _dominant_bpm(x[t1:t2], fs), _dominant_bpm(x[t2:], fs)]
    return {
        "f0_bpm": full,
        "half_gap": float(abs(first - second)),
        "third_spread": float(max(thirds) - min(thirds)),
        "vs_full": float(abs(first - full) + abs(second - full)),
    }


def _periodogram_features(x: np.ndarray, fs: float, f0: float) -> Dict[str, float]:
    params = config.protocol()["features"]
    low, high = params["band_hz"]
    nfft = max(params["minimum_nfft"], 1 << (len(x) - 1).bit_length())
    freqs, power = scipy.signal.periodogram(x - np.mean(x), fs=fs, nfft=nfft, detrend=False)
    band = (freqs >= low) & (freqs <= high)
    f, p = freqs[band], power[band]
    half_width = params["harmonic_halfwidth_bpm"] / 60.0
    template = (np.abs(f - f0) <= half_width) | (np.abs(f - 2.0 * f0) <= half_width)
    signal, noise = p[template].sum(), p[~template].sum()
    off_peak = p[np.abs(f - f0) > half_width]
    return {
        "snr_free": float(10.0 * np.log10(signal / (noise + 1e-9))) if (noise > 0 and signal > 0) else 0.0,
        "band_power_ratio": float(p.sum() / (power.sum() + 1e-9)),
        "peak_prominence": float(p.max() / off_peak.max()) if len(off_peak) and off_peak.max() > 0 else 1.0,
    }


def _spectral(x: np.ndarray, fs: float) -> Dict[str, float]:
    n = len(x)
    centred = x - np.mean(x)
    freqs, magnitude, band = _spectrum(x, fs)
    usable = band.any() and magnitude[band].sum() > 0
    f0 = float(freqs[band][np.argmax(magnitude[band])]) if usable else FALLBACK_HZ
    try:
        phase = np.unwrap(np.angle(scipy.signal.hilbert(centred)))
        drift = float(np.std(np.diff(phase) / (2.0 * np.pi) * fs) / (f0 + 1e-9))
    except Exception:  # the analytic signal is undefined for degenerate windows
        drift = 0.0
    energy = magnitude[band].sum() + 1e-9
    near_peak = np.abs(freqs - f0) <= config.protocol()["features"]["peak_halfwidth_hz"]
    shares = magnitude[band] / energy
    t = np.arange(n) / fs
    sine, cosine = np.sin(2.0 * np.pi * f0 * t), np.cos(2.0 * np.pi * f0 * t)
    fitted = (np.dot(sine, centred) / (np.dot(sine, sine) + 1e-9)) * sine
    fitted = fitted + (np.dot(cosine, centred) / (np.dot(cosine, cosine) + 1e-9)) * cosine
    return {
        "f0_hz": f0,
        "if_drift": drift,
        "peak_concentration": float(magnitude[near_peak].sum() / energy),
        "spec_entropy": float(-(shares * np.log(shares + 1e-9)).sum()),
        "residual_energy": float(np.var(centred - fitted) / (np.var(centred) + 1e-9)),
        **_periodogram_features(x, fs, f0),
    }


def window_features(signal: npt.ArrayLike, bounds: Sequence[Tuple[int, int]]) -> List[Dict[str, float]]:
    fs = float(config.protocol()["sampling_rate_hz"])
    x = np.asarray(signal, dtype=float)
    rows = [{**_multiscale(x[s:e], fs), **_spectral(x[s:e], fs)} for s, e in bounds]
    if not rows:
        return []
    rates = [row["f0_bpm"] for row in rows]
    median = float(np.median(rates))
    previous_rate, previous_jump = 0.0, 0.0
    for w, row in enumerate(rows):
        jump = float(abs(row["f0_bpm"] - previous_rate)) if w > 0 else 0.0
        row["hr_jump2"] = float(abs(jump - previous_jump)) if w > 0 else 0.0
        row["hr_jump"] = jump
        previous_rate, previous_jump = row["f0_bpm"], jump
        row["hr_dev_med"] = float(abs(row["f0_bpm"] - median))
        row["hr_local_sd"] = float(np.std(rates[max(0, w - 1) : min(len(rows), w + 2)]))
    return rows
