from __future__ import annotations

from .features import FEATURE_NAMES
from .frame_motion import MOTION_NAMES

# The column order enters the fitted models, so it is fixed.
COMPOSITE_FEATURES = FEATURE_NAMES
SPECTRAL_SUBSET_FEATURES = ["snr_free", "spec_entropy", "peak_prominence", "peak_concentration"]

LOGISTIC_SCORES = {"composite": COMPOSITE_FEATURES, "spectral_subset": SPECTRAL_SUBSET_FEATURES}
BAGGING_SCORES = {"frame_motion": MOTION_NAMES}
