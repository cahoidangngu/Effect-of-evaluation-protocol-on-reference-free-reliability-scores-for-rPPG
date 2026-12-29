from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from core import config


def _scale_model(features: np.ndarray, abs_error: np.ndarray, offset: float) -> Callable[[np.ndarray], np.ndarray]:
    scaler = StandardScaler().fit(features)
    model = LinearRegression().fit(scaler.transform(features), np.log(abs_error + offset))
    return lambda x: np.exp(model.predict(scaler.transform(x)))


def conformal_half_width(abs_error: np.ndarray, features: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    params = config.protocol()["trained_scores"]
    x = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
    ordered = sorted(set(subjects.tolist()))
    half_width = np.zeros(len(abs_error))
    for k, held_out in enumerate(ordered):
        others = np.asarray([s for s in ordered if s != held_out])
        shuffled = others[np.random.default_rng(params["seed"] + k).permutation(len(others))]
        fit_rows = np.isin(subjects, list(set(shuffled[: len(others) // 2].tolist())))
        calibration = np.isin(subjects, list(set(shuffled[len(others) // 2 :].tolist())))
        test = subjects == held_out
        sigma = _scale_model(x[fit_rows], abs_error[fit_rows], params["conformal_offset_bpm"])
        ratios = np.sort(abs_error[calibration] / sigma(x[calibration]))
        rank = int(np.ceil((len(ratios) + 1) * (1 - params["conformal_alpha"])))
        q = float(ratios[rank - 1]) if rank <= len(ratios) else float("inf")
        half_width[test] = q * sigma(x[test])
    return half_width
