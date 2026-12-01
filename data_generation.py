"""Generate the nine synthetic (seasonality x trend) benchmark series.

Writes dataset/season{1..3}_trend{1..3}.csv and dataset/generated_dataset.{png,eps}.
Requires dataset/trend3.csv, which supplies the third trend.

Usage:
    python data_generation.py
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import DATASET_DIR, SEASON_TYPES, TREND_TYPES
from source.generate_season import generate_season
from source.generate_trend import generate_trend


def main():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    # Shared time axis for all series
    x = np.linspace(0, 50, 100)

    # External reference trend for trend type 3
    trend3_path = DATASET_DIR / "trend3.csv"
    try:
        df_trend3 = pd.read_csv(trend3_path)
    except FileNotFoundError:
        print(f"Warning: '{trend3_path}' not found. Trend type 3 will raise an error.")
        df_trend3 = None

    fig, axes = plt.subplots(3, 3, figsize=(18, 18), sharey=True)

    for season_type in SEASON_TYPES:
        for trend_type in TREND_TYPES:
            y_season = generate_season(x, season_type)
            y_trend = generate_trend(x, trend_type, df=df_trend3)
            y_total = y_season + y_trend

            ax = axes[season_type - 1, trend_type - 1]
            ax.plot(x, y_total, "-o", markersize=4)
            ax.set_title(f"Season: {season_type} | Trend: {trend_type}", fontsize=12)
            ax.grid(True, linestyle="--", alpha=0.6)

            pd.DataFrame({
                "time": x,
                "value": y_total,
                "trend": y_trend,
                "seasonality": y_season,
            }).to_csv(DATASET_DIR / f"season{season_type}_trend{trend_type}.csv", index=False)

    plt.tight_layout()
    fig.savefig(DATASET_DIR / "generated_dataset.eps", format="eps", dpi=300, bbox_inches="tight")
    fig.savefig(DATASET_DIR / "generated_dataset.png", format="png", dpi=300, bbox_inches="tight")
    print(f"Saved datasets to {DATASET_DIR}")

    # Skip the window on headless servers (no display -> non-interactive backend).
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
