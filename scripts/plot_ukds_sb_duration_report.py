"""Plot the full-sample SB AIPW estimates by signal duration."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, MaxNLocator
import numpy as np


def plot(source, output):
    results = json.loads(source.read_text())["signals"]
    panels = (("kwh_per_event", "kWh per household per event"),
              ("kwh_per_hour", "kWh per household per signal hour"))
    colors = {"sb_high": "#9b4562", "sb_low": "#397384"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.2))
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.145, right=.965, top=.79, bottom=.12, hspace=.52, wspace=.37)
    fig.text(.145, .93, "System balancing response by window length", weight="bold", fontsize=18, color="#202c3b")

    for column, (signal, rows) in enumerate(results.items()):
        duration = list(rows)
        labels = [f"All ({rows[tag]['events']})" if tag == "pooled" else f"{tag} h ({rows[tag]['events']})"
                  for tag in duration]
        for row, (metric, unit) in enumerate(panels):
            ax = axes[row, column]
            contrasts = [rows[tag][metric]["aipw"] for tag in duration]
            pooled = contrasts[0]["estimate"]
            values = np.array([item["estimate"] for item in contrasts])
            low, high = np.array([item["ci95"] for item in contrasts]).T
            ax.axvline(0, color="#9aa5b2", lw=.9)
            ax.axvline(pooled, color=colors[signal], lw=1, ls="--", alpha=.55)
            for i, (x, lo, hi) in enumerate(zip(values, low, high, strict=True)):
                ax.errorbar(x, i, xerr=[[x - lo], [hi - x]], fmt="D" if i == 0 else "o",
                            color=colors[signal], markersize=5, capsize=3)
            ax.set_yticks(range(len(labels)), labels)
            ax.set_ylim(len(labels) - .55, -.45)
            ax.set_xlabel(unit, fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            if row == 1:
                ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.tick_params(labelsize=9, length=0)
            ax.grid(axis="y", color="#e1e7ee")
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title("High-price signals" if signal == "sb_high" else "Low-price signals",
                             loc="left", fontsize=12)
    legend = [
        Line2D([], [], lw=0, marker="D", color="#526172", label="All durations"),
        Line2D([], [], lw=0, marker="o", color="#526172", label="One duration"),
    ]
    fig.legend(handles=legend, title="AIPW estimates and 95% CIs • Event counts in parentheses",
               loc="upper left", bbox_to_anchor=(.143, .90), ncol=2, frameon=False,
               borderaxespad=0, fontsize=9, title_fontsize=9, alignment="left")
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
