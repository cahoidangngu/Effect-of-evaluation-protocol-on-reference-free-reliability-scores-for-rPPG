#!/usr/bin/env python
import argparse
from multiprocessing import Pool
from pathlib import Path

import _bootstrap

from core import config
from scores.retrain import retrain_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=config.RESULTS_DIR / "windows", help="output of step 2")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "scores")
    parser.add_argument("--dataset", nargs="+", choices=config.DATASET_IDS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    selected = [config.dataset_name(i) for i in args.dataset or []] or config.present_datasets(args.tables)
    with Pool(args.workers) as pool:
        for dataset in selected:
            retrain_dataset(args.tables, dataset, args.output, pool)
            print("trained", dataset, flush=True)


if __name__ == "__main__":
    main()
