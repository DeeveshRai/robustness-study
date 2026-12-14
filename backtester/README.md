# Study backtester

Run the complete study from the repository root:

```powershell
.\.venv\Scripts\python.exe -B main.py spy 1999-01-03 2025-12-31 daily
```

This reuses or fetches the requested raw cache, prepares features/targets,
runs the existing Ridge/random forest comparison for validation (2018–2021)
and test (2022–2025), then backtests each model/period independently.
The existing model settings and training schedule are unchanged.

Outputs in `data/experiments/spy_1999-01-03_2025-12-31/`:

- `two_model_results.csv`: existing predictive metrics and baselines.
- `{model}_{period}_predictions.csv`: dated model predictions.
- `{model}_{period}_trades.csv`: executed one-share trades.
- `{model}_{period}_equity.csv`: daily marked equity.

Each backtest starts with 1000 cash (`main.py --starting-cash` overrides it).
A positive prediction targets one share long; zero/negative targets flat.
Signals execute at `target_entry_date`'s adjusted open, after the prediction
observation date. Consecutive positive predictions retain the position.
Without another prediction the position closes at its target exit open;
the final position always closes at the final target exit open. Equity uses
adjusted closes. Adjusted prices match the training target's price basis.
Fees and slippage remain zero. Position sizing and portfolio accounting are
the existing one-share implementation. The zero-return and historical-mean
predictive baselines are not run as trading strategies.

Replay one saved prediction file with the same cleaned price history:

```powershell
.\.venv\Scripts\python.exe -B -m backtester.cli data/cleaned/spy_1999-01-03_2025-12-31.csv data/experiments/spy_1999-01-03_2025-12-31/ridge_test_predictions.csv 1000
```

The standalone backtester writes trades/equity to `data/backtests` by default.
It requires one asset, ordered unique dates, finite predictions/prices, and
target dates matching the next two observed market bars. It never uses actual
returns to decide trades. Use the repository's root virtual environment and
requirements; the backtester adds no dependencies.
