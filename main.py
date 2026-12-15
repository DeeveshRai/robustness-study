import argparse
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from data_pipeline.batching.batching import batches
from data_pipeline.cleaning.cleaning import cleaning
from data_pipeline.contracts import prepare_daily_observations, require_daily_frequency
from data_pipeline.csv_saver import CSVsaver
from data_pipeline.fetcher import Fetcher
from data_pipeline.normaliser import Normaliser
from features.featureEngineer import FeatureEngineer
from training.target_gen import TargetGenerator
from training.row_eligibility import select_model_rows


def create_feature_vector(data_dataframe):
    return FeatureEngineer(data_dataframe).create_feature_dataframe()


def add_target_return(data_dataframe, feature_dataframe):
    return TargetGenerator(
        data_dataframe, feature_dataframe
    ).calculate_next_open_to_open_return()


def run_pipeline(symbol, start, end, freq, api_key=None):
    """Reuse raw data when available, then rebuild all derived datasets."""
    require_daily_frequency(freq)
    file_path = os.path.join("data", "raw", f"{symbol}_{start}_{end}.csv")
    if not os.path.exists(file_path):
        Fetcher(api_key, symbol, start, end, freq).fetch()

    # Combine chunks before cleaning so ordering and uniqueness are global.
    raw = pd.concat(batches(file_path), ignore_index=True)
    normalised = Normaliser(symbol, start, end).normalise(raw)
    cleaned = cleaning(normalised, "cleaned", symbol, start, end)
    observations = prepare_daily_observations(cleaned, symbol)
    features = create_feature_vector(observations)
    result = add_target_return(observations, features)
    model_ready, excluded = select_model_rows(result)
    CSVsaver("features", symbol, start, end).save_as_csv(result)
    CSVsaver("model_ready", symbol, start, end).save_as_csv(model_ready)
    CSVsaver("excluded", symbol, start, end).save_as_csv(excluded)
    return result


def run_study(symbol, start, end, freq, api_key=None, starting_cash=1000, *, config=None):
    """Prepare market history, compare the existing models, then backtest each."""
    from train_models import train_and_evaluate

    options = {}
    if config is not None:
        config.validate()
        if (symbol.upper(), start, end, freq, starting_cash) != (
                config.asset, config.start, config.end, config.freq, config.starting_cash):
            raise ValueError("Study arguments must match ExperimentConfig")
        options = {
            "model_parameters": {config.model: config.resolved_model_parameters()},
            "strategy": config.strategy,
            "strategy_parameters": config.strategy_parameters,
        }
    features = run_pipeline(symbol, start, end, freq, api_key)
    ready, _ = select_model_rows(features)
    prices = pd.read_csv(Path("data/cleaned") / f"{symbol}_{start}_{end}.csv")
    output_dir = Path("data/experiments") / f"{symbol}_{start}_{end}"
    if config is not None:
        output_dir = (Path(config.output_dir) if config.output_dir is not None
                      else output_dir / f"{config.model}_{config.strategy}")
    results = train_and_evaluate(
        ready, ["validation", "test"], prices=prices,
        output_dir=output_dir, starting_cash=starting_cash, **options,
    )
    results.to_csv(output_dir / ("metrics.csv" if config is not None else "two_model_results.csv"), index=False)
    if config is not None:
        from dataclasses import asdict

        specification = asdict(config)
        specification["model_parameters"] = config.resolved_model_parameters()
        (output_dir / "config.json").write_text(
            json.dumps(specification, indent=2, default=str) + "\n", encoding="utf-8"
        )
    print(f"Saved prediction metrics and backtest records to {output_dir.resolve()}")
    return results


def main(argv=None):
    from experiment import ExperimentConfig, run_experiment
    from registries import ASSET_REGISTRY, MODEL_REGISTRY, STRATEGY_REGISTRY

    parser = argparse.ArgumentParser()
    parser.add_argument("symbol", nargs="?", help="Legacy study symbol (SPY only)")
    parser.add_argument("start", nargs="?", default="1999-01-03")
    parser.add_argument("end", nargs="?", default="2025-12-31")
    parser.add_argument("freq", nargs="?", choices=["daily"], default="daily")
    parser.add_argument("--model", choices=list(MODEL_REGISTRY))
    parser.add_argument("--strategy", choices=list(STRATEGY_REGISTRY))
    parser.add_argument("--asset", type=str.upper, choices=sorted(ASSET_REGISTRY))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--starting-cash", type=float, default=1000)
    args = parser.parse_args(argv)
    if args.symbol is not None and args.symbol.upper() not in ASSET_REGISTRY:
        parser.error(f"Unsupported asset {args.symbol!r}; choose from {sorted(ASSET_REGISTRY)}")
    if args.symbol is not None and args.asset is not None and args.symbol.upper() != args.asset:
        parser.error("positional symbol and --asset must agree")
    if (args.model is None) != (args.strategy is None):
        parser.error("--model and --strategy must be supplied together")
    if args.threshold is not None and args.strategy != "threshold":
        parser.error("--threshold requires --strategy threshold")
    if args.model is None:
        if args.seed is not None or args.output_dir is not None:
            parser.error("--seed and --output-dir require --model and --strategy")
        if args.symbol is None or args.asset is not None:
            parser.error("select --model and --strategy, or supply the legacy positional study arguments")
    try:
        config = ExperimentConfig(
            model=args.model or "ridge", strategy=args.strategy or "directional",
            asset=args.asset or (args.symbol or "SPY").upper(),
            strategy_parameters={} if args.threshold is None else {"threshold": args.threshold},
            seed=args.seed, start=args.start, end=args.end, freq=args.freq,
            starting_cash=args.starting_cash, output_dir=args.output_dir,
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    load_dotenv()
    if args.model is None:
        return run_study(args.symbol, args.start, args.end, args.freq,
                         os.getenv("API_KEY"), args.starting_cash)
    return run_experiment(config, api_key=os.getenv("API_KEY"))


if __name__ == "__main__":
    main()
