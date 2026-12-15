# Study backtester and research experiments

Run all commands from the repository root using the root virtual environment.
The pipeline reuses or fetches Tiingo history, prepares features and next
open-to-open targets, trains walk-forward models, evaluates predictions, and
backtests the selected strategy. A cache miss requires `API_KEY` in `.env`
(or an API key supplied to the programmatic entry point).

## Select an experiment

```powershell
.\.venv\Scripts\python.exe -B main.py --model ridge --strategy directional
.\.venv\Scripts\python.exe -B main.py --model linear --strategy threshold --threshold 0.002
.\.venv\Scripts\python.exe -B main.py --model random_forest --strategy threshold --threshold 0.002 --asset SPY --seed 42
```

| Option | Behaviour |
| --- | --- |
| `--model` | `ridge`, `linear`, `elastic_net`, `random_forest`, or `hist_gradient_boosting`. |
| `--strategy` | `directional` or `threshold`; supply together with `--model`. |
| `--asset` | Defaults to `SPY`, currently the only registered asset; CLI symbols are case insensitive. |
| `--threshold` | Non-negative finite return magnitude for the threshold strategy; defaults to `0.002` (0.2%). Rejected for other strategies. |
| `--seed` | Integer in `[0, 2**32 - 1]`, passed as the model's `random_state`. Rejected when the estimator does not support it (`linear`). Its effect depends on the estimator and solver. |
| `--starting-cash` | Finite positive starting cash; defaults to `1000`. |
| `--output-dir` | Optional directory for this experiment's outputs. |

History defaults to `1999-01-03` through `2025-12-31`, at daily frequency.
To override the history, retain the existing positional arguments:

```powershell
.\.venv\Scripts\python.exe -B main.py spy 2011-01-03 2025-12-31 daily --model ridge --strategy directional
```

These history arguments do not change the validation/test boundaries. The
existing study uses five-year training windows, quarterly retraining,
validation in 2018–2021, testing in 2022–2025, and the existing label-availability
checks. Short histories may not supply enough training data for these windows.
No configuration selection or tuning is performed using test outcomes.

The original comparison command remains supported:

```powershell
.\.venv\Scripts\python.exe -B main.py spy 1999-01-03 2025-12-31 daily
```

It runs both Ridge and random forest with the original settings and the
directional strategy. Existing `train_models.py` and training module entry
points are retained. The new experiment interface initially limits assets to
SPY; unsupported assets are rejected before acquisition.

## Programmatic experiments

CLI parsing is separate from orchestration. `run_experiment` calls the same
`run_study`, `run_pipeline`, and `train_and_evaluate` used by the existing study:

```python
from experiment import ExperimentConfig, run_experiment

config = ExperimentConfig(
    model="random_forest",
    strategy="threshold",
    asset="SPY",
    model_parameters={"n_estimators": 100, "max_depth": 5},
    strategy_parameters={"threshold": 0.002, "negative_threshold": -0.003},
    seed=42,
)
metrics = run_experiment(config, api_key="your-tiingo-key")
```

`ExperimentConfig` also accepts `start`, `end`, `freq`, `starting_cash`, and
`output_dir`. Model parameters override the established study settings for
Ridge/random forest; other models use their estimator defaults. Stochastic
models retain the existing default seed of 42 unless overridden. A supplied
seed conflicting with an explicit `random_state` is rejected. Registry choices,
constructor parameters, estimator parameter constraints, history dates, and
incompatible strategy options are validated before data acquisition.
Programmatic asset symbols use the registry's uppercase `SPY` identifier.

## Shared contracts and strategy injection

`prediction.py` defines the immutable `Prediction` dataclass: `timestamp`,
`asset`, `predicted_return`, and optional `lower_bound`/`upper_bound` values.
Returns and bounds are decimal returns. The timestamp is the UTC observation
bar label; the prediction becomes available after that bar completes.
Walk-forward outputs use this contract while retaining the existing CSV schema.
The backtester adapts dated records into these objects before handing them to
strategies. Entry/exit scheduling metadata stays outside the forecast object.
Optional bound columns in saved predictions are accepted; no uncertainty
estimation is performed.

`backtester/strategies/base.py` defines the abstract `Strategy` class and the
string-valued `Signal` enum (`LONG`, `FLAT`, `NO_CHANGE`). Strategies implement
`generate_signal(prediction)` and receive their parameters in constructors.
They decide signals without knowing the estimator, realised returns, execution
prices, position sizing, or accounting.

- `DirectionalStrategy`: positive forecast targets one share long;
  zero/negative forecasts target flat. This preserves the original behaviour.
- `ThresholdStrategy`: forecasts strictly above `threshold` target long;
  forecasts strictly below `negative_threshold` target flat. Inside the band,
  including either boundary, `NO_CHANGE` retains the current position.
  `negative_threshold` defaults to `-threshold` and must be finite and
  non-positive. A zero threshold still returns `NO_CHANGE` for a zero forecast.
  Negative forecasts never open short positions.

Inject a custom strategy directly without modifying the backtesting loop:

```python
from backtester.engine.loop import Loop
from backtester.strategies.threshold import ThresholdStrategy

loop = Loop(prices, predictions, 1000, strategy=ThresholdStrategy(0.002))
loop.iterate_bars()
loop.save("data/backtests", "threshold_run")
```

Omitting `strategy` retains the directional default through the registry.
`PredictionStrategy(predictions).on_bar(timestamp)` remains available as a
compatibility adapter. The old price-based `SMA` utility is unchanged and is
not registered as a prediction-based strategy.

`registries.py` holds `MODEL_REGISTRY`, `STRATEGY_REGISTRY`, and
`ASSET_REGISTRY = {"SPY"}`. The existing `training.models.MODEL_TYPES` name is
an alias for the model registry. Register a new implementation there to make
it selectable; no loop changes, dynamic discovery, abstract registries, asset
metadata objects, or factory hierarchies are required. Orchestration constructs
a fresh strategy for each model/period backtest, so state cannot leak between
those runs. Future confidence/hybrid strategies are not implemented or
registered, and no multi-asset portfolio support is included.

## Timing and accounting

The loop requires one asset, ordered unique dates, finite predictions/prices,
and target dates matching the next two observed market bars. A forecast from
close `t` is evaluated after that observation bar and first executes at the
adjusted open of `t+1`; its target ends at the adjusted open of `t+2`.
These are observed trading bars, so weekends and holidays do not create a
calendar-day shortcut. Strategies cannot override these timing checks.

Consecutive long signals retain one share. A newer prediction's signal takes
precedence over an older prediction's expiry at the same open, including a
threshold `NO_CHANGE` signal. Without another prediction the position closes
at its target exit open; the final position closes at the final target exit
open. Equity uses adjusted closes. Adjusted prices match the training target's
price basis. Fees and slippage remain zero, and portfolio accounting is
unchanged. Zero-return and historical-mean baselines remain predictive metrics,
not trading strategies.

## Outputs and saved-prediction replay

Selected experiments default to:

`data/experiments/spy_1999-01-03_2025-12-31/{model}_{strategy}/`

- `metrics.csv`: selected-model predictive metrics and baselines for each period.
- `config.json`: experiment configuration, including resolved model overrides/seed.
- `{model}_{period}_predictions.csv`: dated model predictions.
- `{model}_{period}_trades.csv`: executed one-share trades.
- `{model}_{period}_equity.csv`: daily marked equity.

Repeated runs in the same directory replace outputs. Use distinct
`--output-dir` values when comparing parameter or seed variants. The original
two-model command retains its original parent directory and
`two_model_results.csv` name, plus per-model/per-period records.

Replay saved predictions against the same cleaned price history:

```powershell
.\.venv\Scripts\python.exe -B -m backtester.cli data/cleaned/spy_1999-01-03_2025-12-31.csv data/experiments/spy_1999-01-03_2025-12-31/ridge_directional/ridge_test_predictions.csv 1000
```

Replay also accepts `--strategy threshold --threshold 0.002` and
`--output-dir`; it writes trades/equity to `data/backtests` by default. This
entry point only replays predictions; `main.py` runs the complete pipeline.
No dependencies were added.

## Tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

`tests/test_modular_pipeline.py` covers prediction bounds, signal boundaries,
registry/configuration validation, invalid CLI options, custom strategy
injection, saved-prediction replay, execution timing, final liquidation, and
complete programmatic/CLI runs with synthetic data, cache reuse and seeded
reproducibility. Existing backtester, training and data-contract tests remain
in place to detect regressions. Integration tests mock the Tiingo fetch only;
they run actual preparation, estimators, evaluation, and backtesting.
