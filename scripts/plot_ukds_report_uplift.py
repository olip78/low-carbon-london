"""Plot the handcrafted X-learner's Qini curves on both calendars."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from plot_ukds_cnn16_uplift import BAND, BG, GRID, INK, LINE_WIDTH, MUTED, PLOT, X_COLOR

SIGNALS = (
    ("sb_high", "sb_high_signal_kwh", "High-price SB", "Extra reduction"),
    ("sb_low", "sb_low_signal_kwh", "Low-price SB", "Extra increase"),
    ("cm", "cm_signal_kwh", "High-price CM", "Extra reduction"),
)


def plot(report, signal, outcome, title, direction, path):
    with plt.rc_context({"font.size": 10, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True, facecolor=BG)
        fig.subplots_adjust(left=.117, right=.97, top=.73, bottom=.26, wspace=.21)
        panels = (("full", "x_learner", "Full-calendar cross-validation"),
                  ("late", "manual", "November–December holdout"))
        for ax, (period, name, label) in zip(axes, panels, strict=True):
            values = report[period][outcome]["rankings"][name]["qini"]
            fractions = 100 * np.asarray(values["fractions"])
            point = [value["estimate"] for value in values["gain"]]
            lower, upper = np.asarray([value["ci95"] for value in values["gain"]]).T
            ax.set_facecolor(PLOT)
            ax.axhline(0, color="#8290a1", lw=.9, zorder=2)
            ax.grid(axis="y", color=GRID, lw=.75)
            ax.fill_between(fractions, lower, upper, color=BAND, alpha=.34, lw=0, zorder=1)
            ax.plot(fractions, point, color=X_COLOR, lw=LINE_WIDTH, zorder=3)
            count = len(report["event_dates"][period][signal])
            ax.set(title=f"{label} · {count} events", xlabel="Households selected (%)",
                   xlim=(0, 100), xticks=np.arange(0, 101, 25))
            ax.title.set_ha("left")
            ax.title.set_position((0., 1.03))
            ax.title.set_color(INK)
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0].set_ylabel(f"{direction} vs random\n(kWh per eligible household per event)")
        fig.text(.117, .9, f"{title} · X-learner with handcrafted features",
                 fontsize=15, weight="bold", color=INK)
        fig.text(.117, .075, "Holdout rankings train on January–October. Grey bands show pointwise 95% household bootstrap intervals.",
                 fontsize=8.5, color=MUTED)
        fig.savefig(path, dpi=210, facecolor=BG)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    report = json.loads(args.results.read_text())
    for signal, outcome, title, direction in SIGNALS:
        plot(report, signal, outcome, title, direction, args.destination / f"report-uplift-{signal}-qini.png")
