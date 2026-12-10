"""Plot the change in questionnaire-group contrasts after adjusting for history."""
import argparse
from datetime import date
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(adjusted, raw, output):
    days = [event["start"] for event in raw["events"]]
    rows = np.arange(len(days))
    group = "with_minus_without_answers"
    labels = [f"{date.fromisoformat(day):%d %b}" for day in days]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 6.6), facecolor="#f5f7fa")
    fig.subplots_adjust(left=.12, right=.97, top=.78, bottom=.13, wspace=.21)
    for ax, metric, title, xlabel in zip(
        axes, ("cm_signal_kwh", "cm_share_pp"), ("High-price electricity use", "High-price share"),
        ("Difference (kWh per household)", "Difference (percentage points)"),
    ):
        model = adjusted["metrics"][metric][group]["event_intervals"]
        observed = raw["metrics"][metric][group]["by_event"]
        point = np.array([model[day]["estimate"] for day in days])
        low, high = np.array([model[day]["ci95"] for day in days]).T
        ax.set_facecolor("#f5f7fa")
        for row in rows[::2]:
            ax.axhspan(row - .5, row + .5, color="#eaf0f6", lw=0)
        ax.axvline(0, color="#65778a", ls="--", lw=1.0, alpha=.8)
        ax.hlines(rows + .12, low, high, color="#6a7c9f", lw=1.05, alpha=.8)
        ax.scatter(point, rows + .12, color="#4b5c89", s=29, zorder=3)
        ax.scatter([observed[day] for day in days], rows - .12, color="#af603a",
                   marker="D", s=25, zorder=3)
        ax.set(yticks=rows, ylim=(len(days) - .5, -.5))
        ax.set_title(title, fontsize=14, fontweight="bold", color="#233248", loc="left")
        ax.set_xlabel(xlabel, fontsize=10, color="#536174")
        ax.tick_params(axis="both", length=0, colors="#536174", labelsize=10)
        ax.spines[:].set_visible(False)
    axes[0].set_yticklabels(labels)
    fig.text(.12, .948, "CM response by questionnaire coverage",
             fontsize=18, fontweight="bold", color="#233248")
    fig.text(.12, .905, "Tariff contrast with questionnaire answers minus tariff contrast without answers",
             fontsize=10, color="#536174")
    markers = [Line2D([], [], marker=mark, color=color, ls="none", markersize=6)
               for mark, color in (("D", "#af603a"), ("o", "#4b5c89"))]
    fig.legend(markers, ["Unadjusted", "AIPW with consumption history"],
               loc="upper left", bbox_to_anchor=(.112, .882), ncol=2, frameon=False, fontsize=10)
    fig.text(.12, .049, "Intervals resample households with fitted models and the 13 events held fixed.",
             fontsize=9, color="#536174")
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--adjusted", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.project / "output" / "eda"
    adjusted = args.adjusted or directory / "cm-history-adjustment.json"
    plot(json.loads(adjusted.read_text()), json.loads((directory / "cm-influence.json").read_text()), args.output)
