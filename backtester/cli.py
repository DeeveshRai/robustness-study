"""Replay saved study predictions against cleaned market prices."""

import argparse
from pathlib import Path

import pandas as pd

from backtester.engine.loop import Loop
from registries import STRATEGY_REGISTRY, create_strategy


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prices", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("starting_cash", type=float)
    parser.add_argument("--output-dir", type=Path, default=Path("data/backtests"))
    parser.add_argument("--strategy", choices=list(STRATEGY_REGISTRY), default="directional")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args(argv)
    if args.threshold is not None and args.strategy != "threshold":
        parser.error("--threshold requires --strategy threshold")
    try:
        strategy = create_strategy(
            args.strategy, {} if args.threshold is None else {"threshold": args.threshold}
        )
    except ValueError as error:
        parser.error(str(error))
    loop = Loop(pd.read_csv(args.prices), pd.read_csv(args.predictions), args.starting_cash,
                strategy=strategy)
    loop.iterate_bars()
    loop.save(args.output_dir, args.predictions.stem)


if __name__ == "__main__":
    main()
