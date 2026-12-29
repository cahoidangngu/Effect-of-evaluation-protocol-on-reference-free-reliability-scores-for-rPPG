#!/usr/bin/env python
import argparse
from pathlib import Path

import _bootstrap

from analysis.run import evaluate
from core import config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=config.RESULTS_DIR / "windows", help="output of step 2")
    parser.add_argument("--scores", type=Path, default=config.RESULTS_DIR / "scores", help="output of step 3")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "tables")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    evaluate(args.tables, args.output, args.scores, args.workers)


if __name__ == "__main__":
    main()
