"""Show whether the household X-learner ranking transfers to later SB events."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


LINES = (
    ("early", "x_learner", "X-learner · early events", "#70618f", "--"),
    ("late", "x_learner", "X-learner · late events", "#8d3759", "-"),
    ("late", "historical_window_load", "Historical load · late events", "#637367", ":"),
)
OUTCOMES = (("sb_high_signal_kwh", "High-price signals"), ("sb_low_signal_kwh", "Low-price signals"))


def plot(source, output):
    result = json.loads(source.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), sharey=True)
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.10, right=.97, top=.73, bottom=.22, wspace=.16)
    fig.text(.10, .925, "Does the X-learner ranking transfer to later SB events?",
             fontsize=18, weight="bold", color="#202c3b")
    for ax, (outcome, title) in zip(axes, OUTCOMES, strict=True):
        ax.axhline(0, color="#88929d", lw=1, zorder=1)
        for period, learner, label, color, style in LINES:
            curve = result[period][outcome]["rankings"][learner]["qini"]
            x = np.asarray(curve["fractions"]) * 100
            y = [point["estimate"] for point in curve["gain"]]
            ax.plot(x, y, color=color, ls=style, lw=2, label=label)
            if period == "late" and learner == "x_learner":
                lo, hi = np.array([point["ci95"] for point in curve["gain"]]).T
                ax.fill_between(x, lo, hi, color=color, alpha=.13, linewidth=0)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_xlabel("Households selected (%)")
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 25))
        ax.grid(axis="y", color="#e1e7ee")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("Extra kWh per eligible household")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.10, .88),
               ncol=3, frameon=False, borderaxespad=0)
    cutoff = result["cutoff_local"]
    fig.text(.10, .055, f"Late events start on or after {cutoff}. The X-learner uses the same held-out ranking in both periods."
             "\nThe band shows pointwise 95% household bootstrap intervals for late events.",
             color="#526172", fontsize=9)
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
