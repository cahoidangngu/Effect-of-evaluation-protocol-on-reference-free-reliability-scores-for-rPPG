#!/usr/bin/env python
import argparse
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=None, help="processes used by steps 3 and 4")
    args = parser.parse_args()
    workers = [] if args.workers is None else ["--workers", str(args.workers)]
    steps = [
        ("3_train_scores.py", workers),
        ("4_evaluate_scores.py", workers),
        ("5_make_tables.py", []),
        ("6_make_figures.py", []),
    ]
    for script, options in steps:
        print(f"== {script}", flush=True)
        subprocess.run([sys.executable, str(SCRIPTS / script), *options], check=True)


if __name__ == "__main__":
    main()
