"""Long/flat threshold signals with a hold band and no short positions."""

from math import isfinite

from backtester.strategies.base import Signal, Strategy
from prediction import Prediction


class ThresholdStrategy(Strategy):
    def __init__(self, threshold=0.002, negative_threshold=None):
        if isinstance(threshold, bool) or not isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        if negative_threshold is None:
            negative_threshold = -threshold
        if (isinstance(negative_threshold, bool) or not isfinite(negative_threshold)
                or negative_threshold > 0):
            raise ValueError("negative_threshold must be finite and non-positive")
        self.threshold = threshold
        self.negative_threshold = negative_threshold

    def generate_signal(self, prediction: Prediction) -> Signal:
        if prediction.predicted_return > self.threshold:
            return Signal.LONG
        if prediction.predicted_return < self.negative_threshold:
            return Signal.FLAT
        return Signal.NO_CHANGE
