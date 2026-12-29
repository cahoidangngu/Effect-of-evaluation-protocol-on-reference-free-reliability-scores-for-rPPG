from __future__ import annotations

import numpy as np
import numpy.typing as npt


def benjamini_hochberg(p_values: npt.ArrayLike) -> npt.NDArray[np.float64]:
    p = np.asarray(p_values, float)
    finite = np.isfinite(p)
    adjusted = np.full(len(p), np.nan)
    if not finite.any():
        return adjusted
    values = p[finite]
    order = np.argsort(values)
    n_tests = len(values)
    result = np.empty(n_tests)
    running = 1.0
    for rank in range(n_tests - 1, -1, -1):
        index = order[rank]
        running = min(running, values[index] * n_tests / (rank + 1))
        result[index] = running
    adjusted[finite] = result
    return adjusted
