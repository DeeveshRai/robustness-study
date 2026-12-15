"""Prediction-based strategy contract; timing belongs to the backtester."""

from abc import ABC, abstractmethod
from enum import Enum

from prediction import Prediction


class Signal(str, Enum):
    LONG = "LONG"
    FLAT = "FLAT"
    NO_CHANGE = "NO_CHANGE"


class Strategy(ABC):
    @abstractmethod
    def generate_signal(self, prediction: Prediction) -> Signal:
        """Return a desired position or leave the current position unchanged."""
