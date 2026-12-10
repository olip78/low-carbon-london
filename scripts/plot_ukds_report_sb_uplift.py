"""Plot the two cheap-signal X-learner comparisons used in the report."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTCOME = "sb_low_signal_kwh"


def plot(series, title, footnote, output):
    fig, ax = plt.subplots(figsize=(8, 3.25))
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.135, right=.965, top=.72, bottom=.23)
    fig.text(.135, .91, title, color="#202c3b", fontsize=15, weight="bold")
    ax.axhline(0, color="#87909c", lw=1.1)
    for result, label, color, style, band in series:
        curve = result["qini"]
        x = 100 * np.asarray(curve["fractions"])
        estimate = [point["estimate"] for point in curve["gain"]]
        ax.plot(x, estimate, color=color, ls=style, lw=2.2, label=label)
        if band:
            lower, upper = np.array([point["ci95"] for point in curve["gain"]]).T
            ax.fill_between(x, lower, upper, color=color, alpha=.15, linewidth=0)
    ax.set_xticks(np.arange(0, 101, 25))
    ax.set_xlim(0, 100)
    ax.set_xlabel("Households selected (%)")
    ax.set_ylabel("Extra kWh per eligible household")
    ax.grid(axis="y", color="#e1e7ee")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.135, .85),
               ncol=len(series), frameon=False, borderaxespad=0, fontsize=9)
    fig.text(.135, .065, footnote, fontsize=8.5, color="#526172")
    fig.savefig(output, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


def create_figures(results, destination):
    temporal = json.loads((results / "sb-xlearner-temporal.json").read_text())
    pooled = json.loads((results / "sb-pooled-uplift.json").read_text())["results"][OUTCOME]["rankings"]
    early = temporal["early"][OUTCOME]["rankings"]
    late = temporal["late"][OUTCOME]["rankings"]
    plot(
        ((early["x_learner"], "X-learner · early SB", "#70618f", "--", False),
         (late["x_learner"], "X-learner · late SB", "#8d3759", "-", True),
         (late["historical_window_load"], "Historical load · late SB", "#637367", ":", False)),
        "Cheap SB signals · Qini on later events",
        "Shaded area shows pointwise 95% household bootstrap intervals for late SB.",
        destination / "sb-uplift-late-qini.png",
    )
    plot(
        ((pooled["x_learner"], "Household X-learner", "#70618f", "--", False),
         (pooled["x_event_pooled"], "Pooled event X-learner", "#8d3759", "-", True)),
        "Cheap SB signals · Qini with event features",
        "Both rankings use the full SB calendar. Shading shows 95% pointwise intervals for the pooled model.",
        destination / "sb-uplift-event-qini.png",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    create_figures(args.results, args.destination)
