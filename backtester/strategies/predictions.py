"""Long/flat prediction signals with the study's existing entry/exit timing."""

from backtester.strategies.base import Signal, Strategy
from prediction import Prediction


class DirectionalStrategy(Strategy):
    def generate_signal(self, prediction: Prediction) -> Signal:
        return Signal.LONG if prediction.predicted_return > 0 else Signal.FLAT


class PredictionStrategy(DirectionalStrategy):
    """Compatibility adapter for callers using the original scheduled API."""

    def __init__(self, predictions):
        self.signals = {}
        for row in predictions.itertuples(index=False):
            self.signals[row.target_entry_date] = self.generate_signal(Prediction.from_row(row))
            # A subsequent prediction at this open takes precedence over expiry.
            self.signals.setdefault(row.target_exit_date, Signal.FLAT)

    def on_bar(self, timestamp):
        return self.signals.get(timestamp, Signal.NO_CHANGE).value
