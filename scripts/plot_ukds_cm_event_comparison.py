"""Show the paired tariff contrasts for each CM event by questionnaire coverage."""
import argparse
from datetime import date
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import seaborn as sns


def plot(summary, output):
    dates = [event["start"] for event in summary["events"]]
    hours = [event["window_hours"][0] for event in summary["events"]]
    rows = np.arange(len(dates))
    labels = [f"{date.fromisoformat(day):%d %b}  ·  {length:g} h" for day, length in zip(dates, hours)]
    colors = {"with_answers": "#4b5c89", "without_answers": "#b06039"}
    ink, muted = "#233248", "#536174"
    metrics = (("cm_signal_kwh", "Use in high-price hours", "Difference per household (kWh)"),
               ("cm_share_pp", "Share used in high-price hours", "Difference (percentage points)"))

    with sns.axes_style("white"):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11.6, 6.7), facecolor="#f5f7fa")
        fig.subplots_adjust(left=.17, right=.97, top=.78, bottom=.13, wspace=.23)
        for ax, (metric, title, xlabel) in zip(axes, metrics):
            values = summary["metrics"][metric]["contrasts"]
            left, right = ([values[group]["by_event"][day] for day in dates]
                           for group in ("with_answers", "without_answers"))
            ax.set_facecolor("#f5f7fa")
            for row in rows[::2]:
                ax.axhspan(row - .5, row + .5, color="#eaf0f6", lw=0)
            ax.axvline(0, color="#65778a", ls="--", lw=1.0, alpha=.8)
            ax.hlines(rows, np.minimum(left, right), np.maximum(left, right), color="#8595a8", lw=1.3)
            for group, xs, marker in zip(colors, (left, right), ("o", "D")):
                ax.scatter(xs, rows, color=colors[group], marker=marker, s=43,
                           edgecolor="#f5f7fa", linewidth=.45, zorder=3)
            ax.set(yticks=rows, ylim=(len(dates) - .5, -.5))
            ax.set_title(title, fontsize=14, fontweight="bold", color=ink, loc="left", pad=10)
            ax.set_xlabel(xlabel, fontsize=10, color=muted)
            ax.tick_params(axis="both", length=0, colors=muted, labelsize=10)
            ax.spines[:].set_visible(False)
            ax.margins(x=.08)
        axes[0].set_yticklabels(labels)
        fig.text(.17, .948, "Household response to 13 constraint management events",
                 fontsize=17, fontweight="bold", color=ink)
        fig.text(.17, .901, "2013  ·  Each row shows the event start and total hours at the high rate",
                 fontsize=10, color=muted)
        for_legend = [Line2D([], [], marker=marker, color=color, linestyle="none", markersize=7)
                      for color, marker in zip(colors.values(), ("o", "D"))]
        fig.legend(for_legend, ["With questionnaire answers", "Without questionnaire answers"],
                   loc="upper left", bbox_to_anchor=(.162, .883), ncol=2, frameon=False,
                   labelcolor=ink, fontsize=10)
        fig.text(.17, .049, "Dynamic tariff minus flat tariff, after subtracting each household’s use in matched no-signal windows.",
                 fontsize=9, color=muted)
        fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads((args.project / "output" / "eda" / "cm-influence.json").read_text())
    plot(summary, args.output)
