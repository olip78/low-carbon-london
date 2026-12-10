"""Show AIPW estimates by start time in each SB price-duration group."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot(source, output):
    results = json.loads(source.read_text())["signals"]
    panels = (("sb_high", "High-price signals", "#9b4562"),
              ("sb_low", "Low-price signals", "#397384"))
    starts = list(range(2, 24, 3))
    fig, axes = plt.subplots(3, 2, figsize=(11.4, 7.3), sharex=True, sharey="row")
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.10, right=.965, top=.84, bottom=.14, wspace=.16, hspace=.45)
    fig.text(.10, .946, "System balancing response by start time", fontsize=20, weight="bold", color="#202c3b")
    fig.text(.10, .900, "AIPW estimates and 95% household intervals  •  Each point represents 2–3 signal dates",
             fontsize=10, color="#526172")
    fig.text(.022, .50, "kWh per household per signal hour", rotation=90, va="center", fontsize=10)
    fig.text(.532, .072, "Signal start time (London local time)", ha="center", fontsize=10)
    fig.text(.10, .032, "Panels compare events of the same length. Intervals use the observed event dates.",
             fontsize=9, color="#526172")

    for column, (key, title, color) in enumerate(panels):
        for row, duration in enumerate(("3", "6", "12")):
            ax = axes[row, column]
            cells = results[key][duration]
            stats = [entry["kwh_per_hour"] for entry in cells.values()]
            x = [int(start[:2]) + int(start[3:]) / 60 for start in cells]
            point = np.array([s["estimate"] for s in stats])
            lower, upper = np.array([s["ci95"] for s in stats]).T
            ax.axhline(0, color="#9aa5b2", lw=.9)
            ax.errorbar(x, point, yerr=[point - lower, upper - point],
                        fmt="o", color=color, markersize=5, capsize=3, lw=1.2)
            ax.set_title(f"{title} · {duration} h", loc="left", fontsize=11, pad=5)
            ax.set_xticks(starts, [f"{h:02d}:00" for h in starts])
            ax.set_xlim(1, 24)
            ax.grid(axis="y", color="#e1e7ee")
            ax.tick_params(length=0, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
