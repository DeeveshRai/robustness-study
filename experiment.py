"""Configuration and programmatic entry point for complete research experiments."""

from dataclasses import dataclass, field
from datetime import date
from math import isfinite
from pathlib import Path

from registries import ASSET_REGISTRY, MODEL_REGISTRY, create_strategy
from training.models import create_model


@dataclass
class ExperimentConfig:
    model: str
    strategy: str
    asset: str = "SPY"
    model_parameters: dict = field(default_factory=dict)
    strategy_parameters: dict = field(default_factory=dict)
    seed: int | None = None
    start: str = "1999-01-03"
    end: str = "2025-12-31"
    freq: str = "daily"
    starting_cash: float = 1000
    output_dir: Path | None = None

    def __post_init__(self):
        self.model_parameters = dict(self.model_parameters)
        self.strategy_parameters = dict(self.strategy_parameters)
        self.validate()

    def resolved_model_parameters(self):
        # Preserve the established comparison settings for existing study models.
        from train_models import MODEL_PARAMETERS

        parameters = dict(MODEL_PARAMETERS.get(self.model, {}))
        parameters.update(self.model_parameters)
        model = create_model(self.model, parameters)
        if self.model in ("elastic_net", "random_forest", "hist_gradient_boosting"):
            parameters.setdefault("random_state", model.get_params()["random_state"])
        if self.seed is not None:
            if (isinstance(self.seed, bool) or not isinstance(self.seed, int)
                    or not 0 <= self.seed < 2**32):
                raise ValueError("seed must be an integer between 0 and 2**32 - 1")
            if "random_state" not in model.get_params():
                raise ValueError(f"Model {self.model!r} does not support --seed/random_state")
            if "random_state" in self.model_parameters and parameters["random_state"] != self.seed:
                raise ValueError("seed conflicts with model_parameters['random_state']")
            parameters["random_state"] = self.seed
        return parameters

    def validate(self):
        if self.model not in MODEL_REGISTRY:
            raise ValueError(f"Unknown model {self.model!r}; choose from {list(MODEL_REGISTRY)}")
        if self.asset not in ASSET_REGISTRY:
            raise ValueError(f"Unsupported asset {self.asset!r}; choose from {sorted(ASSET_REGISTRY)}")
        create_strategy(self.strategy, self.strategy_parameters)
        try:
            model = create_model(self.model, self.resolved_model_parameters())
            model._validate_params()
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid configuration for model {self.model!r}: {error}") from error
        try:
            start, end = date.fromisoformat(self.start), date.fromisoformat(self.end)
        except (TypeError, ValueError) as error:
            raise ValueError("start and end must be ISO dates (YYYY-MM-DD)") from error
        if start >= end:
            raise ValueError("start must precede end")
        if self.freq != "daily":
            raise ValueError("Only daily frequency is supported")
        if not isfinite(self.starting_cash) or self.starting_cash <= 0:
            raise ValueError("starting_cash must be finite and positive")


def run_experiment(config: ExperimentConfig, api_key=None):
    """Run data preparation, walk-forward evaluation, and strategy backtests.

    No argument parsing or environment mutation is required. Relative paths
    use the caller's working directory, as in the existing study pipeline.
    """
    from main import run_study

    config.validate()  # Also validate configurations modified after construction.
    return run_study(
        config.asset.lower(), config.start, config.end, config.freq,
        api_key=api_key, starting_cash=config.starting_cash, config=config,
    )
