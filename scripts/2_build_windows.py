#!/usr/bin/env python
import argparse
from multiprocessing import get_context
from pathlib import Path

import _bootstrap

from core import config
from core.build import build_dataset
from datasets import open_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=config.DATASET_IDS)
    parser.add_argument("--root", type=Path, help="folder of the recordings (default: configs/datasets.yaml)")
    parser.add_argument("--signals", type=Path, default=config.RESULTS_DIR / "signals", help="output of step 1")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "windows")
    parser.add_argument("--only", nargs="+", metavar="VIDEO_ID", help="process these recordings only")
    parser.add_argument("--skip-elgendi", action="store_true", help="leave the Elgendi readout empty (Python < 3.10)")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    with get_context("spawn").Pool(args.workers) as pool:
        dataset = open_dataset(args.dataset, args.root)
        build_dataset(dataset, args.signals, args.output, pool, args.only, not args.skip_elgendi)
    print("tables written to", args.output)


if __name__ == "__main__":
    main()
