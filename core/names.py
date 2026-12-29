from __future__ import annotations

from typing import Dict

import pandas as pd

REFERENCES = ("waveform", "device")
FILE_REFERENCE = {"waveform": "wave", "device": "device"}

READOUTS = {
    "uninterpolated_peak": "I1",
    "welch_peak": "welch",
    "unconstrained_peaks": "I2",
    "elgendi_peaks": "elgendi",
}
LABEL_LEVELS = {
    "threshold_3": "y3",
    "threshold_8": "y8",
    "threshold_10": "y10",
    "aami": "y_aami",
    "exclude_2_6": "N1_a_2_6",
    "exclude_3_7": "N1_b_3_7",
    "exclude_3_10": "N1_c_3_10",
}
# level -> suffix of the window-level file
GRID_FILES = {
    "default": "",
    "window_6s": "_len6",
    "window_8s": "_len8",
    "window_12s": "_len12",
    "after_babac": "_babac",
    "after_arevalillo": "_arev",
}
SCORES = {
    "composite": "comp",
    "spectral_subset": "spectral",
    "conformal_half_width": "conformal_h",
    "frame_motion": "fm",
}
TRAINED_SCORES = tuple(SCORES)
# score name in result tables -> short name
RESULT_SCORES = {
    "composite": "comp",
    "snr": "SNR",
    "n_sqi": "N",
    "k_sqi": "K",
    "frame_motion": "FM",
    "spectral_subset": "spectral",
    "conformal_half_width": "conformal_h",
}
DISPLAY_EXTRACTORS = {
    "OMIT": "OMIT",
    "LGI": "LGI",
    "POS": "POS",
    "CHROM": "CHROM",
    "BP4D-pseudo_EfficientPhys": "BP4D-EP",
    "iBVP_EfficientPhys": "iBVP-EP",
    "SCAMPS_FactorizePhys": "SCAMPS-FP",
    "PURE_iBVPNet": "PURE-iBN",
    "BP4D-pseudo_PhysNet": "BP4D-PN",
    "UBFC-rPPG_FactorizePhys": "UBFC-FP",
    "PURE_FactorizePhys": "PURE-FP",
    "iBVP_FactorizePhys": "iBVP-FP",
}
DISPLAY_SCORES = {
    "composite": "Composite",
    "spectral_subset": "Spectral Subset",
    "conformal_half_width": "Conformal Half-width",
    "snr": "SNR",
    "n_sqi": "N$_\\mathrm{SQI}$",
    "k_sqi": "K$_\\mathrm{SQI}$",
    "frame_motion": "Frame Motion",
}


def column_map(grid: str) -> Dict[str, str]:
    columns = {
        "hr_ref_wave": "hr_reference_waveform",
        "hr_ref_device": "hr_reference_device",
        "window_idx": "window_index",
        "in_cell_wave": "in_cell_waveform",
        "variant_excluded_wave": "excluded_by_variation",
        "hr_est_default": f"hr_estimate__{grid}",
        "snr": f"snr_db__{grid}",
        "err_default": "abs_error_waveform",
        "err_default_device": "abs_error_device",
    }
    for reference, short in FILE_REFERENCE.items():
        suffix = "" if reference == "waveform" else "_dev"
        label = "y5" if grid == "default" else "y"
        columns[f"{label}_{short}"] = f"label__{grid}__{reference}"
        for score, stored in SCORES.items():
            columns[f"{stored}{suffix}"] = f"{score}__{grid}__{reference}"
        if grid != "default":
            continue
        for level, stored_level in LABEL_LEVELS.items():
            tail = "" if reference == "waveform" else "_device"
            columns[f"{stored_level}{tail}"] = f"label__{level}__{reference}"
            for score, stored in SCORES.items():
                columns[f"{stored}_{stored_level}_{short}"] = f"{score}__{level}__{reference}"
        for readout, stored_readout in READOUTS.items():
            columns[f"y5_{stored_readout}_{short}"] = f"label__{readout}__{reference}"
            for score, stored in SCORES.items():
                columns[f"{stored}_{stored_readout}{suffix}"] = f"{score}__{readout}__{reference}"
    if grid == "default":
        for readout, stored_readout in READOUTS.items():
            columns[f"hr_est_{stored_readout}"] = f"hr_estimate__{readout}"
            columns[f"snr_{stored_readout}"] = f"snr_db__{readout}"
    return columns


def to_internal(table: pd.DataFrame, grid: str) -> pd.DataFrame:
    return table.rename(columns=column_map(grid))


def to_file(table: pd.DataFrame, grid: str) -> pd.DataFrame:
    return table.rename(columns={new: old for old, new in column_map(grid).items()})
