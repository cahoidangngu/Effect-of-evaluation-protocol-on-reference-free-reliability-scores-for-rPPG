from __future__ import annotations

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def weighted_auroc(label: npt.ArrayLike, score: npt.ArrayLike, weights: FloatArray, chunk: int = 200) -> FloatArray:
    values = np.asarray(score, float)
    order = np.argsort(values, kind="mergesort")
    ranked = values[order]
    ties = np.concatenate([[0], np.where(np.diff(ranked) != 0)[0] + 1])
    ordered_label = np.asarray(label).astype(float)[order]
    ordered_weights = np.atleast_2d(weights)[:, order]
    result = []
    for start in range(0, ordered_weights.shape[0], chunk):
        block = ordered_weights[start : start + chunk]
        positive = np.add.reduceat(block * ordered_label, ties, axis=1)
        negative = np.add.reduceat(block * (1.0 - ordered_label), ties, axis=1)
        below = np.cumsum(negative, axis=1) - negative
        numerator = (positive * (below + 0.5 * negative)).sum(axis=1)
        denominator = positive.sum(axis=1) * negative.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            result.append(np.where(denominator > 0, numerator / denominator, np.nan))
    return np.concatenate(result)


def make_finite(score: npt.ArrayLike) -> FloatArray:
    values = np.asarray(score, float).copy()
    finite = values[np.isfinite(values)]
    low, high = (finite.min(), finite.max()) if len(finite) else (0.0, 0.0)
    values[values == np.inf] = high + 1.0
    values[values == -np.inf] = low - 1.0
    return values
