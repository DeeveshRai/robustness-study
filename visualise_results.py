"""Plot the training-results CSV; requires pandas and matplotlib.

Run from the repository root with: python visualise_results.py
Creates two_model_results.png and two_model_results.svg beside this script.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PERIODS = {"validation": ("Validation", "#3b63b8", "o", -.15),
           "test": ("Test", "#008577", "s", .15)}
PREDICTORS = ["ridge", "random_forest", "historical_mean", "zero_return"]
LABELS = {"ridge": "Ridge", "random_forest": "Random forest",
          "historical_mean": "Historical mean", "zero_return": "Zero return",
          "always_positive": "Always positive"}


def draw_panel(ax, data, column, title, xlabel, predictors, *, direction=False, skill=False):
    """Use paired dots so small differences remain visible without truncated bars."""
    all_values = []
    for period, (_, color, marker, offset) in PERIODS.items():
        rows = data.loc[data.period.eq(period)].set_index("predictor")
        values = [float(rows.always_positive_accuracy_pct.iloc[0])
                  if name == "always_positive" else float(rows.loc[name, column])
                  for name in predictors]
        if skill:
            values = [value * 100 for value in values]
        all_values.extend(values)
        ys = np.arange(len(predictors)) + offset
        ax.scatter(values, ys, color=color, marker=marker, s=66, zorder=3)
        for x, y in zip(values, ys):
            label = f"{x:+.2f}%" if skill else f"{x:.2f}{'%' if direction else ''}"
            ax.annotate(label, (x, y), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=10, color=color)
    ax.set_yticks(range(len(predictors)), labels=[LABELS[name] for name in predictors])
    ax.set_ylim(len(predictors) - .5, -.6)
    if direction:
        ax.set_xlim(min(all_values) - 3, max(all_values) + 5)
    elif skill:
        lo, hi = min(all_values + [0]), max(all_values + [0])
        ax.set_xlim(lo - .45, hi + 1)
        ax.axvline(0, color="#7b8794", linestyle="--", linewidth=1)
    else:
        lo, hi = min(all_values), max(all_values)
        span = max(hi - lo, 1)
        ax.set_xlim(lo - span * .2 - .5, hi + span * .25 + 1.1)
    ax.set_title(title, loc="left", fontsize=13, fontweight="bold", pad=16)
    ax.set_xlabel(xlabel, labelpad=9)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="x", alpha=.17)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#aab4be")
    ax.tick_params(axis="y", length=0, pad=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/experiments/two_model_results.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "two_model_results.png",
                        help="PNG destination; an SVG with the same stem is also saved")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png":
        parser.error("--output must end in .png")
    data = pd.read_csv(args.input)
    required = {"asset", "period", "predictor", "n_samples", "first_prediction_date",
                "last_prediction_date", "mae_bps", "rmse_bps", "mae_skill_vs_zero",
                "directional_accuracy_pct", "always_positive_accuracy_pct"}
    if required - set(data.columns):
        parser.error(f"Missing columns: {sorted(required - set(data.columns))}")
    if data.asset.nunique() != 1 or data.duplicated(["period", "predictor"]).any():
        parser.error("Expected one asset and one row per period/predictor")
    for period in PERIODS:
        rows = data.loc[data.period.eq(period)]
        if set(rows.predictor) != set(PREDICTORS):
            parser.error(f"Expected all four model/baseline rows for {period}")
        if rows.n_samples.nunique() != 1 or rows.always_positive_accuracy_pct.nunique() != 1:
            parser.error(f"Inconsistent sample counts or directional baseline for {period}")
    numeric = ["mae_bps", "rmse_bps", "mae_skill_vs_zero", "directional_accuracy_pct",
               "always_positive_accuracy_pct"]
    if not np.isfinite(data[numeric].to_numpy(dtype=float)).all():
        parser.error("Chart values must be finite")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": "#203247", "axes.labelcolor": "#405267",
                         "xtick.color": "#617082", "ytick.color": "#203247"})
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    draw_panel(axes[0, 0], data, "mae_bps", "Mean absolute error", "Return error (basis points) · lower is better", PREDICTORS)
    draw_panel(axes[0, 1], data, "rmse_bps", "Root mean squared error", "Return error (basis points) · lower is better", PREDICTORS)
    draw_panel(axes[1, 0], data, "mae_skill_vs_zero", "MAE improvement over zero return",
               "Error reduction (%) · higher is better", PREDICTORS[:-1], skill=True)
    draw_panel(axes[1, 1], data, "directional_accuracy_pct", "Correct return direction",
               "Sign accuracy (%) · higher is better", PREDICTORS[:-1] + ["always_positive"], direction=True)
    asset = data.asset.iloc[0]
    fig.suptitle(f"{asset}: Ridge vs random forest", x=.06, y=.97, ha="left", fontsize=23, fontweight="bold")
    descriptions = []
    for period, (label, color, marker, _) in PERIODS.items():
        row = data.loc[data.period.eq(period)].iloc[0]
        descriptions.append(f"{label}: {str(row.first_prediction_date)[:4]}–{str(row.last_prediction_date)[:4]} · {int(row.n_samples):,} forecasts")
    handles = [Line2D([0], [0], color=color, marker=marker, linestyle="", markersize=8)
               for _, color, marker, _ in PERIODS.values()]
    fig.legend(handles, descriptions, loc="upper left", bbox_to_anchor=(.052, .93), ncol=2, frameon=False)
    fig.text(.06, .054, "1 basis point = 0.01 percentage points of return. Dot plots use zoomed axes; values are shown to two decimals.", fontsize=10, color="#617082")
    fig.text(.06, .031, "Zero return is the error baseline. Always positive is the directional baseline; zero-return sign accuracy is omitted.", fontsize=10, color="#617082")
    fig.subplots_adjust(left=.145, right=.97, bottom=.145, top=.82, wspace=.51, hspace=.6)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200, facecolor="white")
    fig.savefig(args.output.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    print(f"Saved {args.output.resolve()}")
    print(f"Saved {args.output.with_suffix('.svg').resolve()}")


if __name__ == "__main__":
    main()
