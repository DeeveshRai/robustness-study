r"""Train Ridge and random forest and save their walk-forward metrics as CSV.

Defaults reproduce the comparison: five-year training windows, quarterly
retraining, validation in 2018--2021, and testing in 2022--2025. Model settings
are fixed in advance; no tuning or model selection uses the test period.
Inputs must be an existing single-asset model-ready CSV from the pipeline.

From the repository root:
    .\.venv\Scripts\python.exe -B train_models.py
    .\.venv\Scripts\python.exe -B train_models.py --period validation
    .\.venv\Scripts\python.exe -B train_models.py --input data/model_ready/example.csv --output results.csv

MAE/RMSE use decimal returns; *_bps columns multiply them by 10,000.
Directional accuracy is exact sign agreement, with zero a separate sign.
Skill scores are fractions: positive means improvement over zero return.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from backtester.engine.loop import Loop
from training.data_splitter import DataSplitter, WindowConfig
from training.evaluation import regression_metrics
from training.models import create_model
from training.walk_forward import WalkForwardRunner
from registries import create_strategy


ROOT = Path(__file__).resolve().parent
MODEL_PARAMETERS = {
    "ridge": {"alpha": 1.0},
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_leaf": 20,
        "random_state": 42,
        "n_jobs": 1,
    },
}


def train_and_evaluate(data, periods, *, prices=None, output_dir=None, starting_cash=1000,
                       model_parameters=None, strategy="directional", strategy_parameters=None):
    """Return pooled model/baseline metrics for each requested period."""
    if prices is not None:
        if output_dir is None:
            raise ValueError("An output directory is required for backtest results")
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    model_parameters = MODEL_PARAMETERS if model_parameters is None else model_parameters
    if not model_parameters:
        raise ValueError("At least one model is required")
    create_strategy(strategy, strategy_parameters)  # Validate before training.
    window = WindowConfig("fixed", train_years=5, validation_months=3, step_months=3)
    rows = []
    for period in periods:
        period_data = data
        if period == "validation":
            period_data = data.loc[
                (data.date < DataSplitter.TEST_START)
                & (data.target_exit_date < DataSplitter.TEST_START)
            ]
        reference = None
        for model_name, parameters in model_parameters.items():
            print(f"Training {model_name}: {period}...", flush=True)
            result = WalkForwardRunner().run(
                period_data,
                window,
                model_factory=lambda name=model_name, params=parameters: create_model(name, params),
                period=period,
            )
            predictions = result.predictions
            if prices is not None:
                prefix = f"{model_name}_{period}"
                predictions.to_csv(output_dir / f"{prefix}_predictions.csv", index=False)
                backtest = Loop(
                    prices, predictions, starting_cash,
                    strategy=create_strategy(strategy, strategy_parameters),
                )
                backtest.iterate_bars()
                backtest.save(output_dir, prefix)
            keys = predictions[["asset", "date", "actual_return"]].reset_index(drop=True)
            if reference is not None:
                if not keys.equals(reference):
                    raise ValueError("Models must be evaluated on identical observations")
            else:
                reference = keys
            actual = predictions.actual_return.to_numpy()
            forecasts = {model_name: predictions.predicted_return.to_numpy()}
            if model_name == next(iter(model_parameters)):
                # Baselines are identical for both models, so report them once.
                means = {}
                for fitted in result.windows:
                    train = period_data.loc[
                        (period_data.date >= fitted.train_start)
                        & (period_data.date <= fitted.train_end)
                        & (period_data.target_exit_date < fitted.fit_before)
                    ]
                    means[fitted.window_id] = train.target_return.mean()
                forecasts["zero_return"] = predictions.baseline_prediction.to_numpy()
                forecasts["historical_mean"] = predictions.window_id.map(means).to_numpy()
            zero_mae = float(np.abs(actual).mean())
            zero_mse = float(np.square(actual).mean())
            for predictor, forecast in forecasts.items():
                metrics = regression_metrics(actual, forecast)
                rows.append({
                    "asset": predictions.asset.iloc[0],
                    "period": period,
                    "predictor": predictor,
                    "first_prediction_date": predictions.date.min().date().isoformat(),
                    "last_prediction_date": predictions.date.max().date().isoformat(),
                    "n_windows": len(result.windows),
                    "train_years": window.train_years,
                    "retrain_months": window.step_months,
                    "parameters": json.dumps(parameters if predictor == model_name else {}, sort_keys=True),
                    **metrics,
                    "mae_bps": metrics["mae"] * 10000,
                    "rmse_bps": metrics["rmse"] * 10000,
                    "directional_accuracy_pct": metrics["directional_accuracy"] * 100,
                    "always_positive_accuracy_pct": float((actual > 0).mean() * 100),
                    "mae_skill_vs_zero": 1 - metrics["mae"] / zero_mae if zero_mae else np.nan,
                    "mse_skill_vs_zero": 1 - float(np.square(forecast - actual).mean()) / zero_mse if zero_mse else np.nan,
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path,
                        default=ROOT / "data/model_ready/spy_1999-01-03_2025-12-31.csv")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/experiments/two_model_results.csv")
    parser.add_argument("--period", choices=["validation", "test", "both"], default="both")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    data = pd.read_csv(args.input)
    for column in ["date", "target_entry_date", "target_exit_date"]:
        data[column] = pd.to_datetime(data[column], utc=True, errors="raise")
    periods = ["validation", "test"] if args.period == "both" else [args.period]
    results = train_and_evaluate(data, periods)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results[["period", "predictor", "n_samples", "mae_bps", "rmse_bps",
                   "directional_accuracy_pct"]].to_string(index=False))
    print(f"Saved results to {args.output.resolve()}")


if __name__ == "__main__":
    main()
