"""Plot leave-one-event-out sensitivity from the saved CM influence results."""

import argparse
from datetime import date
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(source, output):
    data = json.loads(source.read_text())["metrics"]
    labels = (
        ("cm_signal_kwh", "High-price use", "kWh per household per event"),
        ("cm_share_pp", "High-price share", "Percentage points"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharey=True)
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.126, right=.97, top=.75, bottom=.16, wspace=.16)
    fig.text(.126, .92, "Does one event drive the CM result?", fontsize=20, weight="bold", color="#202c3b")
    for ax, (key, title, unit) in zip(axes, labels):
        cm = data[key]["contrasts"]["all"]
        events = sorted(cm["by_event"])
        gaps = np.array([cm["by_event"][event] for event in events])
        values = (gaps.sum() - gaps) / (len(gaps) - 1)
        np.testing.assert_allclose(gaps.mean(), cm["raw"], atol=1e-10)
        np.testing.assert_allclose([values.min(), values.max()],
                                   [cm["leave_one_event_out"][side]["gap"] for side in ("min", "max")])
        y = np.arange(len(events))
        ax.scatter(values, y, color="#51788d", s=28, zorder=3)
        ax.axvline(cm["raw"], color="#9b4562", lw=1.6)
        ax.set_yticks(y, [date.fromisoformat(event).strftime("%d %b") for event in events])
        ax.set_ylim(len(events) - .5, -.5)
        ax.grid(axis="y", color="#e1e7ee", zorder=0)
        ax.set_title(title, loc="left", fontsize=13, pad=8)
        ax.set_xlabel(unit, fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, labelsize=9)
    axes[0].set_ylabel("CM event omitted", fontsize=10)
    markers = [
        Line2D([], [], lw=0, marker="o", color="#51788d", label="One event omitted"),
        Line2D([], [], color="#9b4562", label="All 13 events"),
    ]
    fig.legend(handles=markers, loc="upper left", bbox_to_anchor=(.125, .87), ncol=2,
               frameon=False, borderaxespad=0, fontsize=10)
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
