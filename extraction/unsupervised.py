from __future__ import annotations

import numpy as np

from core import config

from .face_detection import add_toolbox_to_path
from .postprocess import postprocess


def run_unsupervised(method: str, crops: np.ndarray) -> np.ndarray:
    add_toolbox_to_path()
    from unsupervised_methods.methods.CHROME_DEHAAN import CHROME_DEHAAN
    from unsupervised_methods.methods.LGI import LGI
    from unsupervised_methods.methods.OMIT import OMIT
    from unsupervised_methods.methods.POS_WANG import POS_WANG

    fs = float(config.protocol()["sampling_rate_hz"])
    methods = {
        "CHROM": lambda x: CHROME_DEHAAN(x, fs),
        "POS": lambda x: POS_WANG(x, fs),
        "LGI": LGI,
        "OMIT": OMIT,
    }
    raw = methods[method](crops.astype(np.float64))
    return postprocess(np.asarray(raw, dtype=np.float64).reshape(-1), False)
