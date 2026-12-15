"""Execute dated model signals against the study's adjusted daily bars."""

import numpy as np
import pandas as pd

from backtester.engine.execution import ExecutionV1
from backtester.engine.portfolio import Portfolio
from backtester.strategies.base import Signal, Strategy
from data_pipeline.contracts import prepare_daily_observations
from prediction import Prediction
from registries import create_strategy


class Loop:
    def __init__(self, prices, predictions, starting_cash=1000, *, strategy: Strategy | None = None):
        predictions = predictions.copy()
        if predictions.empty:
            raise ValueError("Backtesting requires predictions")
        predictions = prepare_daily_observations(predictions)
        for column in ("target_entry_date", "target_exit_date"):
            predictions[column] = pd.to_datetime(predictions[column], utc=True, errors="raise")
            if predictions[column].isna().any():
                raise ValueError("Prediction target dates must be known")
        if not np.isfinite(predictions["predicted_return"].to_numpy(dtype=float)).all():
            raise ValueError("Predicted returns must be finite")
        prices = prepare_daily_observations(prices, predictions.asset.iloc[0])
        values = prices[["adjOpen", "adjClose"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Adjusted prices must be finite and positive")
        dates = pd.Index(prices.date)
        observations = dates.get_indexer(predictions.date)
        entries = dates.get_indexer(predictions.target_entry_date)
        exits = dates.get_indexer(predictions.target_exit_date)
        if ((observations < 0).any() or (entries < 0).any() or (exits < 0).any()
                or not np.array_equal(entries, observations + 1)
                or not np.array_equal(exits, observations + 2)):
            raise ValueError("Predictions must reference the next two observed market opens")
        self.prices = prices.loc[
            (prices.date >= predictions.date.min())
            & (prices.date <= predictions.target_exit_date.max())
        ]
        self.strategy = create_strategy() if strategy is None else strategy
        if not isinstance(self.strategy, Strategy):
            raise TypeError("strategy must implement Strategy")
        self.predictions = {
            row.date: (Prediction.from_row(row), row.target_entry_date, row.target_exit_date)
            for row in predictions.itertuples(index=False)
        }
        self.portfolio = Portfolio(starting_cash)
        self.execution = ExecutionV1(0, 0, self.portfolio)
        self.trade_record_store = []
        self.equity_curve = []

    def iterate_bars(self):
        scheduled = {}
        for row in self.prices.itertuples(index=False):
            signal = scheduled.pop(row.date, Signal.NO_CHANGE)
            trade = self.execution.execute(
                signal.value, self.portfolio.position, row.adjOpen, row.date, 1
            )
            if trade != "NO_CHANGE":
                self.trade_record_store.append(trade)
            self.equity_curve.append({
                "timestamp": row.date,
                "equity": self.portfolio.calculate_equity(row.adjClose),
            })
            # A forecast becomes available only after this observation bar.
            if row.date in self.predictions:
                prediction, entry, exit_date = self.predictions[row.date]
                signal = Signal(self.strategy.generate_signal(prediction))
                scheduled[entry] = signal
                # A newer prediction takes precedence over the older expiry.
                scheduled.setdefault(exit_date, Signal.FLAT)

    def save(self, output_dir, prefix):
        from pathlib import Path

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(self.trade_record_store, columns=[
            "timestamp", "action", "fill_price", "quantity", "signal"
        ]).to_csv(output_dir / f"{prefix}_trades.csv", index=False)
        pd.DataFrame(self.equity_curve).to_csv(
            output_dir / f"{prefix}_equity.csv", index=False
        )
