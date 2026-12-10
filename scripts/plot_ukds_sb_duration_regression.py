"""Fit descriptive regressions of SB response on event duration."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import linregress

from evaluate_ukds_tariff_did import SEED
from plot_ukds_tariff_signals import BLUE, INK, MUTED, PINK

KINDS = (("sb_high", "SB High", PINK), ("sb_low", "SB Low", BLUE))
OUTCOMES = (("signal_kwh", "kWh per household per event"),
            ("signal_kwh_per_hour", "kWh per household per window hour"))


def fit(rows, outcome):
    result = linregress(rows["hours"], rows[outcome])
    return {"events": len(rows), "slope": float(result.slope),
            "intercept": float(result.intercept), "r2": float(result.rvalue**2)}


def summarize(events):
    result = {}
    for kind, _, _ in KINDS:
        rows = events[events["kind"].eq(kind)]
        result[kind] = {
            "by_duration": {
                int(hours): {"events": len(block), **{col: float(block[col].mean()) for col, _ in OUTCOMES}}
                for hours, block in rows.groupby("hours")
            },
            "regressions": {col: fit(rows, col) for col, _ in OUTCOMES},
        }
        if kind == "sb_low":
            result[kind]["regressions_without_24_hours"] = {
                col: fit(rows[rows["hours"].lt(24)], col) for col, _ in OUTCOMES
            }
    return result


def plot(events, results, output):
    rng = np.random.default_rng(SEED)
    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        fig, axes = plt.subplots(2, 2, sharex=True, sharey="row", figsize=(10, 6), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.1, right=.97, top=.79, bottom=.16, wspace=.14, hspace=.38)
        for j, (kind, title, color) in enumerate(KINDS):
            group = events[events["kind"].eq(kind)]
            precision = rng.uniform(-.20, .20, len(group))
            for i, (metric, unit) in enumerate(OUTCOMES):
                ax = axes[i, j]
                ax.axhline(0, color="#7c8795", linewidth=1, linestyle="--")
                ax.scatter(group["hours"] + precision, group[metric], color=color, alpha=.68,
                           s=29, edgecolors="white", linewidths=.5, zorder=3)
                model = results[kind]["regressions"][metric]
                t = np.array([group["hours"].min(), group["hours"].max()])
                ax.plot(t, model["intercept"] + model["slope"] * t, color=color, linewidth=1.7)
                med = results[kind]["by_duration"]
                ax.scatter(list(med), [row[metric] for row in med.values()], color=INK,
                           marker="D", s=29, zorder=4)
                ax.set_xticks([3, 6, 12, 24])
                ax.set_xlim(1.7, 25.3)
                ax.tick_params(labelsize=8, length=0)
                ax.text(.96, .09, f"R² = {model['r2']:.2f}", ha="right", va="bottom",
                        transform=ax.transAxes, fontsize=9, color=INK,
                        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 2})
                if j == 0:
                    ax.set_ylabel(unit, fontsize=8.5)
                if i == 0:
                    ax.set_title(f"{title} · {len(group)} events", loc="left", fontsize=11, color=color)
                ax.grid(axis="x", visible=False)
                sns.despine(ax=ax, left=True, bottom=True)
        fig.suptitle("SB response by price-window duration", x=.10, y=.96, ha="left",
                     fontsize=17, fontweight="bold", color=INK)
        fig.text(.10, .897, "One dot per event · diamonds show means at each duration · lines show linear fits",
                 fontsize=9, color=MUTED)
        fig.supxlabel("Window length (hours)", y=.082, fontsize=9)
        fig.text(.10, .033,
                 "Response relative to matched no-signal days, dynamic tariff minus control. Points jittered horizontally.",
                 fontsize=8.5, color=MUTED)
        fig.savefig(output, dpi=185)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    prior = json.loads((args.project / "output/eda/event-response-spread.json").read_text())
    events = pd.DataFrame(prior["events"])
    events = events.loc[events["kind"].isin([kind for kind, _, _ in KINDS])].copy()
    events["hours"] = events["window_hours"].str[0]
    np.testing.assert_allclose(events["signal_kwh"] / events["hours"], events["signal_kwh_per_hour"])
    result = summarize(events)
    plot(events, result, args.plot)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
