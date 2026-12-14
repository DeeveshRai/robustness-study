"""Replay saved study predictions against cleaned market prices."""

import argparse
from pathlib import Path

import pandas as pd

from backtester.engine.loop import Loop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("starting_cash", type=float)
    parser.add_argument("--output-dir", type=Path, default=Path("data/backtests"))
    args = parser.parse_args()
    loop = Loop(pd.read_csv(args.prices), pd.read_csv(args.predictions), args.starting_cash)
    loop.iterate_bars()
    loop.save(args.output_dir, args.predictions.stem)


if __name__ == "__main__":
    main()
