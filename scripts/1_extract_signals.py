#!/usr/bin/env python
import argparse
from pathlib import Path

import _bootstrap

from core import config, signals
from datasets import open_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=config.DATASET_IDS)
    parser.add_argument("--root", type=Path, help="folder of the recordings (default: configs/datasets.yaml)")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "signals")
    parser.add_argument("--device", default="cuda:0", help="cuda:<index> or cpu")
    parser.add_argument("--only", nargs="+", metavar="VIDEO_ID", help="process these recordings only")
    args = parser.parse_args()

    from extraction.pipeline import Extractor

    dataset = open_dataset(args.dataset, args.root)
    extractor = Extractor(dataset, args.device)
    for recording in dataset.recordings():
        if args.only and recording.video_id not in args.only:
            continue
        path = args.output / dataset.name / signals.file_name(recording.video_id)
        signals.save(path, extractor.run(recording))
        print(recording.video_id, flush=True)


if __name__ == "__main__":
    main()
