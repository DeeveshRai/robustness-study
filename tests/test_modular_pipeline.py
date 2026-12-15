import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtester.cli import main as replay
from backtester.engine.loop import Loop
from backtester.strategies.base import Signal, Strategy
from backtester.strategies.predictions import DirectionalStrategy, PredictionStrategy
from backtester.strategies.threshold import ThresholdStrategy
from data_pipeline.caching import Caching
from experiment import ExperimentConfig, run_experiment
from main import main
from prediction import Prediction
from registries import ASSET_REGISTRY, MODEL_REGISTRY, STRATEGY_REGISTRY, create_strategy
from training.models import MODEL_TYPES, create_model


class ComponentTests(unittest.TestCase):
    def forecast(self, value, **kwargs):
        return Prediction("2021-01-07", "SPY", value, **kwargs)

    def test_prediction_bounds_and_validation(self):
        plain = self.forecast(0.01)
        self.assertIsNone(plain.lower_bound)
        self.assertIsNone(plain.upper_bound)
        self.assertEqual(plain.timestamp, pd.Timestamp("2021-01-07", tz="UTC"))
        bounded = self.forecast(0.01, lower_bound=-0.02, upper_bound=0.03)
        self.assertEqual((bounded.lower_bound, bounded.upper_bound), (-0.02, 0.03))
        self.assertEqual(self.forecast(0.01, upper_bound=0.03).upper_bound, 0.03)
        for kwargs in ({"lower_bound": 1, "upper_bound": -1}, {"lower_bound": np.nan},
                       {"upper_bound": np.inf}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.forecast(0.01, **kwargs)
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                self.forecast(value)
        for timestamp, asset in ((None, "SPY"), (pd.NaT, "SPY"), ("2021-01-07", "")):
            with self.assertRaises(ValueError):
                Prediction(timestamp, asset, 0.01)

    def test_strategy_contract_and_directional_semantics(self):
        with self.assertRaises(TypeError):
            Strategy()
        strategy = DirectionalStrategy()
        for value, expected in ((0.01, Signal.LONG), (0, Signal.FLAT), (-0.01, Signal.FLAT)):
            self.assertEqual(strategy.generate_signal(self.forecast(value)), expected)

    def test_threshold_boundaries_hold_band_and_asymmetry(self):
        strategy = ThresholdStrategy(0.002)
        for value, expected in ((0.002001, Signal.LONG), (-0.002001, Signal.FLAT),
                                (0.002, Signal.NO_CHANGE), (-0.002, Signal.NO_CHANGE),
                                (0, Signal.NO_CHANGE), (0.001, Signal.NO_CHANGE)):
            with self.subTest(value=value):
                self.assertEqual(strategy.generate_signal(self.forecast(value)), expected)
        asymmetric = ThresholdStrategy(0.002, negative_threshold=-0.004)
        self.assertEqual(asymmetric.generate_signal(self.forecast(-0.003)), Signal.NO_CHANGE)
        self.assertEqual(asymmetric.generate_signal(self.forecast(-0.005)), Signal.FLAT)
        self.assertEqual(ThresholdStrategy(0).generate_signal(self.forecast(0)), Signal.NO_CHANGE)
        for value in (-0.001, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                ThresholdStrategy(value)
        for value in (0.001, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                ThresholdStrategy(negative_threshold=value)

    def test_registries_and_config_validation(self):
        self.assertIs(MODEL_TYPES, MODEL_REGISTRY)
        self.assertEqual(ASSET_REGISTRY, {"SPY"})
        self.assertEqual(set(STRATEGY_REGISTRY), {"directional", "threshold"})
        for name in MODEL_REGISTRY:
            self.assertIsInstance(create_model(name), MODEL_REGISTRY[name])
            ExperimentConfig(name, "directional")
        for name in STRATEGY_REGISTRY:
            self.assertIsInstance(create_strategy(name), Strategy)
        invalid = [
            {"model": "svm"}, {"strategy": "confidence"}, {"asset": "AAPL"},
            {"strategy_parameters": {"threshold": 0.002}},
            {"model_parameters": {"unknown_parameter": 1}},
            {"model_parameters": {"alpha": -1}},
            {"seed": -1}, {"seed": True}, {"seed": 2**32},
            {"model": "linear", "seed": 1},
            {"seed": 2, "model_parameters": {"random_state": 1}},
            {"start": "bad-date"}, {"start": "2026-01-01"},
            {"freq": "hourly"}, {"starting_cash": np.nan},
        ]
        for overrides in invalid:
            kwargs = {"model": "ridge", "strategy": "directional", **overrides}
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ExperimentConfig(**kwargs)
        config = ExperimentConfig("random_forest", "threshold", seed=123,
                                  model_parameters={"n_estimators": 2})
        parameters = config.resolved_model_parameters()
        self.assertEqual(parameters["random_state"], 123)
        self.assertEqual(parameters["n_estimators"], 2)
        self.assertEqual(parameters["max_depth"], 5)


class InjectedBacktesterTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime(["2021-01-07", "2021-01-08", "2021-01-11",
                                "2021-01-12", "2021-01-13", "2021-01-14"], utc=True)
        self.prices = pd.DataFrame({"date": dates, "adjOpen": [10, 11, 12, 13, 14, 15],
                                    "adjClose": [10, 11, 12, 13, 14, 15]})
        self.predictions = pd.DataFrame({
            "asset": "SPY", "date": dates[:4], "target_entry_date": dates[1:5],
            "target_exit_date": dates[2:6], "predicted_return": [0.003, 0.001, -0.003, 0.003],
            "actual_return": -999,
        })

    def test_strategy_interchange_and_legacy_adapter(self):
        directional = Loop(self.prices, self.predictions, strategy=DirectionalStrategy())
        threshold = Loop(self.prices, self.predictions, strategy=ThresholdStrategy(0.004))
        directional.iterate_bars()
        threshold.iterate_bars()
        self.assertEqual([r["fill_price"] for r in directional.trade_record_store], [11, 13, 14, 15])
        self.assertEqual(threshold.trade_record_store, [])
        legacy = PredictionStrategy(self.predictions)
        self.assertEqual(legacy.on_bar(self.prices.date.iloc[1]), "LONG")
        self.assertEqual(legacy.on_bar(self.prices.date.iloc[-1]), "FLAT")
        self.assertEqual(legacy.on_bar(self.prices.date.iloc[0]), "NO_CHANGE")

    def test_threshold_hold_expiry_and_final_liquidation(self):
        loop = Loop(self.prices, self.predictions, strategy=ThresholdStrategy())
        loop.iterate_bars()
        self.assertEqual([r["fill_price"] for r in loop.trade_record_store], [11, 13, 14, 15])
        self.assertEqual(loop.portfolio.position, 0)
        gap = Loop(self.prices, self.predictions.iloc[[0]], strategy=ThresholdStrategy())
        gap.iterate_bars()
        self.assertEqual([r["fill_price"] for r in gap.trade_record_store], [11, 12])

    def test_custom_strategy_receives_only_chronological_predictions_after_open(self):
        class RecordingStrategy(Strategy):
            def __init__(self):
                self.seen = []

            def generate_signal(strategy, prediction):
                # Existing open execution and equity recording happen first.
                self.assertEqual(loop.equity_curve[-1]["timestamp"], prediction.timestamp)
                self.assertFalse(hasattr(prediction, "actual_return"))
                self.assertEqual(len(loop.equity_curve), len(strategy.seen) + 1)
                strategy.seen.append(prediction)
                return Signal.LONG

        strategy = RecordingStrategy()
        forecasts = self.predictions.assign(lower_bound=-0.1, upper_bound=0.1)
        loop = Loop(self.prices, forecasts, strategy=strategy)
        self.assertEqual(strategy.seen, [])
        loop.iterate_bars()
        self.assertEqual([p.timestamp for p in strategy.seen], forecasts.date.tolist())
        self.assertTrue(all(isinstance(p, Prediction) for p in strategy.seen))
        self.assertEqual(strategy.seen[0].lower_bound, -0.1)
        self.assertEqual([r["timestamp"] for r in loop.trade_record_store],
                         self.prices.date.iloc[[1, 5]].tolist())

    def test_injected_strategy_cannot_bypass_timing_validation(self):
        for column, value in (("target_entry_date", self.prices.date.iloc[0]),
                               ("target_exit_date", self.prices.date.iloc[1])):
            changed = self.predictions.copy()
            changed.loc[0, column] = value
            with self.assertRaisesRegex(ValueError, "next two observed"):
                Loop(self.prices, changed, strategy=ThresholdStrategy())
        with self.assertRaises(TypeError):
            Loop(self.prices, self.predictions, strategy=object())

    def test_replay_injects_selected_strategy(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            prices, forecasts = directory / "prices.csv", directory / "predictions.csv"
            self.prices.to_csv(prices, index=False)
            self.predictions.to_csv(forecasts, index=False)
            output = directory / "out"
            replay([str(prices), str(forecasts), "1000", "--output-dir", str(output),
                    "--strategy", "threshold", "--threshold", "0.004"])
            self.assertTrue(pd.read_csv(output / "predictions_trades.csv").empty)


class ExperimentCLITests(unittest.TestCase):
    def test_invalid_cli_fails_before_data_acquisition(self):
        for args in ([], ["--model", "svm", "--strategy", "directional"],
                     ["--model", "ridge"], ["--strategy", "directional"],
                     ["--model", "ridge", "--strategy", "confidence"],
                     ["--model", "ridge", "--strategy", "directional", "--asset", "AAPL"],
                     ["--model", "ridge", "--strategy", "directional", "--threshold", "0.002"],
                     ["--model", "ridge", "--strategy", "threshold", "--threshold", "nan"],
                     ["--model", "ridge", "--strategy", "threshold", "--threshold", "-1"],
                     ["--model", "linear", "--strategy", "directional", "--seed", "1"],
                     ["--model", "ridge", "--strategy", "directional", "--seed", "-1"],
                     ["spy", "bad-date", "2025-12-31", "daily"],
                     ["aapl", "1999-01-03", "2025-12-31", "daily"]):
            with self.subTest(args=args), patch("main.run_pipeline") as pipeline, \
                    contextlib.redirect_stderr(io.StringIO()) as errors, self.assertRaises(SystemExit) as raised:
                main(args)
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("error:", errors.getvalue())
            pipeline.assert_not_called()

    def test_programmatic_and_cli_complete_pipeline_reuses_cache_and_is_reproducible(self):
        dates = pd.bdate_range("2011-01-03", "2025-12-31", tz="UTC")
        steps = np.arange(len(dates))
        price = 100 + steps * 0.02 + np.sin(steps / 5)
        raw = pd.DataFrame({
            "date": dates, "open": price, "close": price + 0.1,
            "high": price + 1, "low": price - 1, "volume": 1000 + steps % 7,
            "adjOpen": price, "adjClose": price + 0.1,
            "adjHigh": price + 1, "adjLow": price - 1, "adjVolume": 1000 + steps % 7,
            "divCash": 0, "splitFactor": 1,
        })
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                config = ExperimentConfig(
                    "random_forest", "threshold", seed=7,
                    model_parameters={"n_estimators": 2},
                    strategy_parameters={"threshold": 0.0002},
                )

                def fetch():
                    Caching("spy", config.start, config.end).cache(raw.to_dict("records"))

                with patch("main.Fetcher.fetch", side_effect=fetch) as fetching:
                    first = run_experiment(config)
                    output = Path("data/experiments/spy_1999-01-03_2025-12-31/random_forest_threshold")
                    snapshots = {p.name: p.read_bytes() for p in output.glob("*.csv")}
                    second = run_experiment(config)
                    pd.testing.assert_frame_equal(first, second)
                    for name, content in snapshots.items():
                        self.assertEqual((output / name).read_bytes(), content)
                    metadata = json.loads((output / "config.json").read_text())
                    self.assertEqual(metadata["model_parameters"]["random_state"], 7)
                    main(["--model", "linear", "--strategy", "directional"])
                    fetching.assert_called_once_with()
                self.assertEqual(set(first.predictor), {"random_forest", "zero_return", "historical_mean"})
                self.assertEqual(set(first.period), {"validation", "test"})
                cli_output = output.parent / "linear_directional"
                self.assertTrue((cli_output / "metrics.csv").is_file())
                for name, folder in (("random_forest", output), ("linear", cli_output)):
                    for period in ("validation", "test"):
                        prefix = f"{name}_{period}"
                        predictions = pd.read_csv(folder / f"{prefix}_predictions.csv")
                        trades = pd.read_csv(folder / f"{prefix}_trades.csv")
                        equity = pd.read_csv(folder / f"{prefix}_equity.csv")
                        self.assertFalse(predictions.empty)
                        self.assertTrue(np.isfinite(equity.equity).all())
                        self.assertEqual(trades.action.iloc[-1], "SELL")
                        self.assertEqual(pd.to_datetime(equity.timestamp.iloc[-1], utc=True),
                                         pd.to_datetime(predictions.target_exit_date, utc=True).max())
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
