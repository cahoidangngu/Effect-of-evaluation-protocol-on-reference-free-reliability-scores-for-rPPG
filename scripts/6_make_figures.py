#!/usr/bin/env python
import argparse
from pathlib import Path

import _bootstrap
import pandas as pd

from core import config
from plots.error_threshold import draw_error_threshold
from plots.reference_labels import draw_reference_labels
from plots.shifts import draw_shift_figures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=config.RESULTS_DIR / "tables", help="output of steps 4 and 5")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "figures")
    args = parser.parse_args()

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(args.tables / f"{name}.csv")

    individual_cells, pairwise_cells = draw_shift_figures(read("individual_shifts"), args.output)
    individual_cells.to_csv(args.tables / "figure_individual_shift.csv", index=False)
    pairwise_cells.to_csv(args.tables / "figure_pairwise_shift.csv", index=False)
    if individual_cells.dataset.isin(["MMPD"]).all():  # no device reference, so there are no labels to compare
        print("fig_reference_labels skipped: it needs a dataset with a device reference")
    else:
        draw_reference_labels(read("reference_label_flips"), args.output)
    draw_error_threshold(read("error_threshold_points"), args.output)
    print("figures written to", args.output)


if __name__ == "__main__":
    main()
