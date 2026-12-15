"""Explicit supported components shared by CLI and programmatic experiments."""

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge

from backtester.strategies.predictions import DirectionalStrategy
from backtester.strategies.threshold import ThresholdStrategy


MODEL_REGISTRY = {
    "ridge": Ridge,
    "linear": LinearRegression,
    "elastic_net": ElasticNet,
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
}

STRATEGY_REGISTRY = {
    "directional": DirectionalStrategy,
    "threshold": ThresholdStrategy,
}

ASSET_REGISTRY = {"SPY"}


def create_strategy(name="directional", parameters=None):
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy {name!r}; choose from {list(STRATEGY_REGISTRY)}")
    try:
        return STRATEGY_REGISTRY[name](**dict(parameters or {}))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid parameters for strategy {name!r}: {error}") from error
