"""Render the existing permutation importance for the two X-learner outcome models."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def label(name):
    if name == "pre":
        return "Baseline expenditure"
    prefixes = {
        "profile_weekend_holiday_": "weekends",
        "profile_weekday_": "weekdays",
        "weekend_minus_weekday_": "weekend–weekday difference",
        "weekend_holiday_": "weekends",
        "weekday_": "weekdays",
    }
    for prefix, group in prefixes.items():
        if name.startswith(prefix):
            name = name.removeprefix(prefix)
            break
    else:
        return name.replace("_", " ").capitalize()
    details = {
        "mean_adjacent_week_shift": "Profile change between adjacent weeks",
        "evening_peak_time_sd_minutes": "Variation in evening peak time",
        "daily_mean_kwh": "Average daily consumption",
        "daily_sd_kwh": "Variation in daily consumption",
    }
    for suffix, statistic in (
        ("_weekly_sd_share", "Weekly variation in share"),
        ("_mean_share", "Mean share"),
        ("_sd_share", "Daily variation in share"),
    ):
        if name.endswith(suffix):
            period = name.removesuffix(suffix).replace("_", " ")
            return f"{statistic}, {period} · {group}"
    return f"{details.get(name, name.replace('_', ' ').capitalize())} · {group}"


def plot(rows, output):
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.2), layout="constrained", sharex=True)
    specifications = (
        ("control_delta_mae", "Flat tariff", "#285d78"),
        ("dynamic_delta_mae", "Dynamic tariff", "#a34735"),
    )
    for ax, (key, title, color) in zip(axes, specifications):
        top = sorted(rows, key=lambda row: row[key], reverse=True)[:8][::-1]
        bars = ax.barh([label(row["feature"]) for row in top], [row[key] for row in top], color=color)
        ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=9)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    axes[-1].set_xlim(0, 1.18 * max(row[key] for row in rows for key, _, _ in specifications))
    axes[-1].set_xlabel("Increase in MAE after permutation (pence per baseline kWh)")
    fig.suptitle("Feature importance in X-learner outcome models", fontweight="bold", fontsize=15)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directory = args.project / "output/eda"
    results = json.loads((directory / "profile-feature-selection.json").read_bytes())
    plot(results["permutation_importance"], args.output or directory / "xlearner-feature-importance.png")
