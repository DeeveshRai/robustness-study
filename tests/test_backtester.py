import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from backtester.engine.loop import Loop
from main import main


class BacktesterTests(unittest.TestCase):
    def setUp(self):
        dates = pd.to_datetime([
            "2021-01-07", "2021-01-08", "2021-01-11",
            "2021-01-12", "2021-01-13", "2021-01-14",
        ], utc=True)
        self.prices = pd.DataFrame({
            "date": dates, "adjOpen": [10, 11, 12, 13, 14, 15],
            "adjClose": [100, 101, 102, 103, 104, 105],
            "open": 999, "close": 999,
        })
        self.predictions = pd.DataFrame({
            "asset": "SPY", "date": dates[:4],
            "target_entry_date": dates[1:5], "target_exit_date": dates[2:6],
            "predicted_return": [0.1, 0.2, 0, 0.1],
            "actual_return": [-100, -100, 100, -100],
        })

    def test_next_observed_opens_hold_zero_flat_and_final_exit(self):
        loop = Loop(self.prices[self.prices.columns[::-1]], self.predictions, 1000)
        loop.iterate_bars()
        trades = pd.DataFrame(loop.trade_record_store)
        self.assertEqual(trades.action.tolist(), ["BUY", "SELL", "BUY", "SELL"])
        self.assertEqual(trades.fill_price.tolist(), [11, 13, 14, 15])
        self.assertEqual(trades.timestamp.tolist(), self.prices.date.iloc[[1, 3, 4, 5]].tolist())
        self.assertEqual(loop.portfolio.position, 0)
        self.assertEqual(loop.portfolio.cash, 1003)
        self.assertEqual(loop.equity_curve[-1]["equity"], 1003)
        self.assertEqual(loop.equity_curve[1]["equity"], 1090)
        changed = self.predictions.copy()
        changed["actual_return"] *= -1
        again = Loop(self.prices, changed)
        again.iterate_bars()
        self.assertEqual(loop.trade_record_store, again.trade_record_store)

    def test_negative_predictions_and_missing_prediction_expiry(self):
        predictions = self.predictions.iloc[[0, 3]].copy()
        predictions.loc[predictions.index[-1], "predicted_return"] = -0.2
        loop = Loop(self.prices, predictions)
        loop.iterate_bars()
        self.assertEqual([t["fill_price"] for t in loop.trade_record_store], [11, 12])
        self.assertEqual(loop.portfolio.position, 0)
        predictions["predicted_return"] = 0
        loop = Loop(self.prices, predictions)
        loop.iterate_bars()
        with tempfile.TemporaryDirectory() as temp:
            loop.save(temp, "flat")
            self.assertTrue(pd.read_csv(Path(temp) / "flat_trades.csv").empty)
            self.assertTrue(pd.read_csv(Path(temp) / "flat_equity.csv").equity.eq(1000).all())

    def test_reject_missing_or_misaligned_prices_and_nonfinite_predictions(self):
        with self.assertRaisesRegex(ValueError, "next two observed"):
            Loop(self.prices.iloc[:-1], self.predictions)
        changed = self.predictions.copy()
        changed.loc[0, "target_entry_date"] = changed.date.iloc[0]
        with self.assertRaisesRegex(ValueError, "next two observed"):
            Loop(self.prices, changed)
        changed = self.predictions.copy()
        changed.loc[0, "predicted_return"] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            Loop(self.prices, changed)
        with self.assertRaisesRegex(ValueError, "asset"):
            Loop(self.prices.assign(asset="AAPL"), self.predictions)

    def test_main_fetches_prepares_predicts_and_backtests_both_models(self):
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
        from data_pipeline.caching import Caching
        from train_models import MODEL_PARAMETERS

        parameters = {name: dict(params) for name, params in MODEL_PARAMETERS.items()}
        # Use both actual estimators with fewer trees for this integration check.
        parameters["random_forest"]["n_estimators"] = 3
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as temp:
            try:
                os.chdir(temp)
                def fetch():
                    Caching("spy", "2011-01-03", "2025-12-31").cache(raw.to_dict("records"))

                with patch("main.Fetcher.fetch", side_effect=fetch) as fetching, patch(
                    "train_models.MODEL_PARAMETERS", parameters
                ), patch("sys.argv", ["main.py", "spy", "2011-01-03", "2025-12-31", "daily"]):
                    main()
                    fetching.assert_called_once_with()
                output = Path("data/experiments/spy_2011-01-03_2025-12-31")
                metrics = pd.read_csv(output / "two_model_results.csv")
                self.assertEqual(len(metrics), 8)
                for model in parameters:
                    for period in ("validation", "test"):
                        prefix = f"{model}_{period}"
                        predictions = pd.read_csv(output / f"{prefix}_predictions.csv")
                        trades = pd.read_csv(output / f"{prefix}_trades.csv")
                        equity = pd.read_csv(output / f"{prefix}_equity.csv")
                        self.assertFalse(predictions.empty)
                        self.assertFalse(trades.empty)
                        self.assertEqual(trades.action.iloc[-1], "SELL")
                        self.assertEqual(pd.to_datetime(equity.timestamp.iloc[-1], utc=True),
                                         pd.to_datetime(predictions.target_exit_date, utc=True).max())
                        self.assertTrue(np.isfinite(equity.equity).all())
            finally:
                os.chdir(original)


if __name__ == "__main__":
    unittest.main()
