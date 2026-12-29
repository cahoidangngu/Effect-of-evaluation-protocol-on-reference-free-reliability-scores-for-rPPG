from __future__ import annotations

from typing import Any, Dict

import numpy as np
import numpy.typing as npt


def threshold_label(abs_error: npt.ArrayLike, threshold_bpm: float) -> npt.NDArray[np.float64]:
    return (np.asarray(abs_error, float) >= threshold_bpm).astype(float)


def aami_label(
    abs_error: npt.ArrayLike, reference_bpm: npt.ArrayLike, floor: float, fraction: float
) -> npt.NDArray[np.float64]:
    limit = np.maximum(floor, fraction * np.asarray(reference_bpm, float))
    return (np.asarray(abs_error, float) > limit).astype(float)


def exclusion_label(abs_error: npt.ArrayLike, low: float, high: float) -> npt.NDArray[np.float64]:
    error = np.asarray(abs_error, float)
    return np.where((error >= low) & (error <= high), np.nan, (error > high).astype(float))


def label_for_level(
    level: str, abs_error: npt.ArrayLike, reference_bpm: npt.ArrayLike, params: Dict[str, Any]
) -> npt.NDArray[np.float64]:
    bands = params["exclusion_bands_bpm"]
    if level in params["thresholds_bpm"]:
        return threshold_label(abs_error, params["thresholds_bpm"][level])
    if level == "aami":
        rule = params["aami"]
        return aami_label(abs_error, reference_bpm, rule["floor_bpm"], rule["fraction_of_reference"])
    if level in bands:
        return exclusion_label(abs_error, *bands[level])
    if level == "after_arevalillo":
        return exclusion_label(abs_error, *bands[params["after_arevalillo_band"]])
    return threshold_label(abs_error, params["default_threshold_bpm"])
