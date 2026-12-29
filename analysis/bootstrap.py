from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
import numpy.typing as npt

from .auroc import weighted_auroc

FloatArray = npt.NDArray[np.float64]


def subject_draw_counts(n_subjects: int, draws: int, seed: int) -> FloatArray:
    rng = np.random.default_rng(seed)
    counts = [np.bincount(rng.choice(n_subjects, n_subjects, True), minlength=n_subjects) for _ in range(draws)]
    return np.stack(counts).astype(float)


class SubjectBootstrap:
    def __init__(self, subjects: npt.ArrayLike, draws: int, seed: int) -> None:
        self.subjects = np.unique(np.asarray(subjects))
        self.counts = subject_draw_counts(len(self.subjects), draws, seed)

    def row_weights(self, subject: npt.ArrayLike) -> FloatArray:
        index = np.searchsorted(self.subjects, np.asarray(subject))
        return np.asarray(self.counts[:, index], dtype=np.float64)

    def auroc(self, label: npt.ArrayLike, score: npt.ArrayLike, subject: npt.ArrayLike) -> Tuple[float, FloatArray]:
        point = float(weighted_auroc(label, score, np.ones(len(np.asarray(label))))[0])
        return point, weighted_auroc(label, score, self.row_weights(subject))

    def ratio(
        self, numerator: npt.ArrayLike, denominator: npt.ArrayLike, subject: npt.ArrayLike
    ) -> Tuple[float, FloatArray]:
        top, bottom = np.asarray(numerator, float), np.asarray(denominator, float)
        weights = self.row_weights(subject)
        with np.errstate(invalid="ignore", divide="ignore"):
            point = float(top.sum() / bottom.sum()) if bottom.sum() else float("nan")
            return point, (weights @ top) / (weights @ bottom)


def percentile_interval(values: npt.ArrayLike, percentiles: Sequence[float]) -> Tuple[float, float]:
    array = np.asarray(values, float)
    array = array[np.isfinite(array)]
    if not len(array):
        return np.nan, np.nan
    return float(np.percentile(array, percentiles[0])), float(np.percentile(array, percentiles[1]))


def two_sided_p(differences: npt.ArrayLike) -> float:
    array = np.asarray(differences, float)
    array = array[np.isfinite(array)]
    return float(min(1.0, 2.0 * min(np.mean(array <= 0), np.mean(array >= 0))))
