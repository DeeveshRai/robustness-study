"""Model-independent forecast consumed by trading strategies."""

from dataclasses import dataclass
from math import isfinite

import pandas as pd


@dataclass(frozen=True)
class Prediction:
    timestamp: pd.Timestamp
    asset: str
    predicted_return: float
    lower_bound: float | None = None
    upper_bound: float | None = None

    def __post_init__(self):
        timestamp = pd.to_datetime(self.timestamp, utc=True, errors="raise")
        if pd.isna(timestamp):
            raise ValueError("Prediction timestamp must be known")
        if not isinstance(self.asset, str) or not self.asset.strip():
            raise ValueError("Prediction asset must be a non-empty symbol")
        object.__setattr__(self, "timestamp", timestamp)
        for name in ("predicted_return", "lower_bound", "upper_bound"):
            value = getattr(self, name)
            if value is None and name != "predicted_return":
                continue
            if value is None or not isfinite(value):
                raise ValueError(f"Prediction {name} must be finite")
        if (self.lower_bound is not None and self.upper_bound is not None
                and self.lower_bound > self.upper_bound):
            raise ValueError("Prediction lower_bound must not exceed upper_bound")

    @classmethod
    def from_row(cls, row):
        """Adapt existing dated CSV records without exposing realised returns."""
        bounds = {}
        for name in ("lower_bound", "upper_bound"):
            value = getattr(row, name, None)
            bounds[name] = None if pd.isna(value) else value
        return cls(row.date, row.asset, row.predicted_return, **bounds)
