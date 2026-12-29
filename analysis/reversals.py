from __future__ import annotations

import pandas as pd

# (row label, factor, level or None for every level of the factor)
ROWS = [
    ("Device, default label", "reference_all_labels", "device_reference@default"),
    ("Device, all eight labels", "reference_all_labels", None),
    ("Error threshold", "threshold", None),
    ("AAMI-type rule", "aami", None),
    ("Borderline exclusion", "borderline_exclusion", None),
    ("Uninterpolated spectral peak", "heart_rate_readout", "uninterpolated_peak"),
    ("Welch spectral peak", "heart_rate_readout", "welch_peak"),
    ("Unconstrained peak detection", "heart_rate_readout", "unconstrained_peaks"),
    ("Elgendi peak detection", "heart_rate_readout", "elgendi_peaks"),
    ("Window length", "window_length", None),
    ("After Babac et al.", "published_variation", "after_babac"),
    ("After Arevalillo-Herraez et al.", "published_variation", "after_arevalillo"),
]
GROUPS = {
    "composite_vs_snr": ["composite - snr"],
    "spectral_subset_vs_snr": ["spectral_subset - snr"],
    "n_sqi_vs_k_sqi": ["n_sqi - k_sqi"],
    "other_five": [
        "n_sqi - snr",
        "frame_motion - snr",
        "n_sqi - frame_motion",
        "spectral_subset - composite",
        "conformal_half_width - composite",
    ],
}


def reversal_table(pairwise: pd.DataFrame) -> pd.DataFrame:
    records = []
    for label, factor, level in ROWS:
        record = {"variation": label}
        for group, pairs in GROUPS.items():
            selected = pairwise[(pairwise.factor == factor) & pairwise.pair.isin(pairs)]
            if level:
                selected = selected[selected.level == level]
            record[f"{group}_supported_reversals"] = int(selected.supported_reversal.sum())
            record[f"{group}_sign_changes"] = int(selected.sign_change.sum())
            record[f"{group}_comparisons"] = len(selected)
        records.append(record)
    return pd.DataFrame(records)
