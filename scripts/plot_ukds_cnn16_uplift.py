"""Draw the report Qini comparisons in a common layout."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BG = "#f0f3f7"
PLOT = "#fcfdff"
INK = "#202c3b"
MUTED = "#536172"
X_COLOR = "#8d3759"
ALT_COLOR = "#306883"
BAND = "#a9b5c2"
GRID = "#dce4ec"
LINE_WIDTH = 2.
SB = ("sb_high_signal_kwh", "sb_low_signal_kwh")
CM = ("cm_signal_kwh", "cm_share_pp")
SB_LABELS = ("High-price signals", "Low-price signals")
CM_LABELS = ("High-price electricity use", "High-price share of use")
ENERGY = "Extra kWh reduction\nper eligible household"
SHARE = "Extra percentage-point reduction\nper eligible household"


def plot(data, outcomes, panels, ylabels, series, band, title, footnote, path):
    with plt.rc_context({"font.size": 10, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK}):
        fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), facecolor=BG)
        fig.subplots_adjust(left=.105, right=.965, top=.73, bottom=.22, wspace=.34)
        for ax, key, label, ylabel in zip(axes, outcomes, panels, ylabels, strict=True):
            ax.set_facecolor(PLOT)
            ax.axhline(0, color="#8290a1", lw=.9, zorder=2)
            ax.grid(axis="y", color=GRID, linewidth=.75)
            for i, (period, model, name, color, style) in enumerate(series):
                curve = data[period][key]["rankings"][model]["qini"]
                fraction = np.asarray(curve["fractions"]) * 100
                gain = curve["gain"]
                if i == band:
                    low, high = np.asarray([row["ci95"] for row in gain]).T
                    ax.fill_between(fraction, low, high, color=BAND, alpha=.34, linewidth=0, zorder=1)
                ax.plot(fraction, [row["estimate"] for row in gain],
                        label=name, color=color, ls=style, lw=LINE_WIDTH, zorder=3)
            ax.set(title=label, xlabel="Households selected (%)", ylabel=ylabel, xlim=(0, 100),
                   xticks=np.arange(0, 101, 25))
            ax.title.set_ha("left")
            ax.title.set_position((0., 1.02))
            ax.title.set_color(INK)
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
        fig.text(.105, .93, title, fontsize=16, weight="bold", color=INK)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, loc="upper left", bbox_to_anchor=(.101, .877),
                   ncol=len(series), fontsize=9, columnspacing=1.6)
        fig.text(.105, .07, footnote, fontsize=8.5, color=MUTED)
        fig.savefig(path, dpi=210, facecolor=BG)
        plt.close(fig)


def create(source, dest):
    sb = json.loads((source / "sb-cnn16-report-uplift.json").read_text())["results"]
    cm = json.loads((source / "cm-cnn16-report-uplift.json").read_text())["results"]
    plot(sb, SB, SB_LABELS, (ENERGY, "Extra kWh increase\nper eligible household"),
         (("early", "x_learner", "X-learner · early", X_COLOR, ":"),
          ("late", "x_learner", "X-learner · late", X_COLOR, "-")),
         1, "SB targeting on later events",
         "Early and late curves use the same ranking. Grey shows pointwise 95% intervals for the late curve.",
         dest / "sb-cnn16-late-qini.png")
    plot(sb, SB, SB_LABELS, (ENERGY, "Extra kWh increase\nper eligible household"),
         (("full", "x_learner", "Household X-learner", X_COLOR, ":"),
          ("full", "x_event_pooled", "Pooled event X-learner", ALT_COLOR, ":")),
         1, "SB targeting with event features",
         "Both curves use the full calendar. Grey shows pointwise 95% intervals for the pooled event model.",
         dest / "sb-cnn16-event-qini.png")
    plot(cm, CM, CM_LABELS, (ENERGY, SHARE),
         (("full", "x_learner", "X-learner · full", X_COLOR, ":"),
          ("late", "x_learner", "X-learner · late", X_COLOR, "-"),
          ("full", "causal_forest", "Forest · full", ALT_COLOR, ":"),
          ("late", "causal_forest", "Forest · late", ALT_COLOR, "-")),
         1, "CM targeting on the full calendar and on later events",
         "The late check uses four events. Grey shows pointwise 95% intervals for the late X-learner.",
         dest / "cm-cnn16-qini.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    create(args.source, args.destination)
