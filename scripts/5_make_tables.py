#!/usr/bin/env python
import argparse
from pathlib import Path

import _bootstrap

from analysis.tables import make_tables
from core import config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", type=Path, default=config.RESULTS_DIR / "windows", help="output of step 2")
    parser.add_argument("--output", type=Path, default=config.RESULTS_DIR / "tables")
    args = parser.parse_args()
    make_tables(args.tables, args.output)


if __name__ == "__main__":
    main()
