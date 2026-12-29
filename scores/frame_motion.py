from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

MOTION_NAMES = ["TI", "FMx", "FMy", "FSM"]


def window_motion(per_frame: Optional[Mapping[str, np.ndarray]], start: int, end: int) -> Dict[str, float]:
    if per_frame is None or end > len(per_frame["TI"]):
        return {name: float("nan") for name in MOTION_NAMES}
    inner = slice(start + 1, end)
    values = {name: float(per_frame[name][inner].mean()) for name in MOTION_NAMES if name != "TI"}
    return {"TI": float(per_frame["TI"][inner].max()), **values}
