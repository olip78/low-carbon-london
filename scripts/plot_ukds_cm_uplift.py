"""Show held-out ranking evaluation for the two CM response outcomes."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTCOMES = (
    ("cm_signal_kwh", "High-price electricity use", "Extra kWh reduction per eligible household"),
    ("cm_share_pp", "High-price share of use", "Extra pp reduction per eligible household"),
)
SERIES = (
    ("full", "x_learner", "X-learner · full", "#8d3759", ":"),
    ("early", "x_learner", "X-learner · early", "#70618f", "--"),
    ("late", "x_learner", "X-learner · late", "#8d3759", "-"),
)


COMPARISON = (
    SERIES[0],
    SERIES[2],
    ("full", "causal_forest", "Forest · full", "#336884", ":"),
    ("late", "causal_forest", "Forest · late", "#336884", "-"),
)

EVENT_COMPARISON = (
    SERIES[0],
    SERIES[2],
    ("full", "x_event", "Event X-learner · full", "#336884", ":"),
    ("late", "x_event", "Event X-learner · late", "#336884", "-"),
)

def plot(source, output):
    results = json.loads(source.read_text())["results"]
    rankings = results["late"]["cm_signal_kwh"]["rankings"]
    if "x_event" in rankings:
        series = EVENT_COMPARISON
        band_model = "x_event"
        title = "Do window lengths improve CM uplift rankings?"
        lines = ("Full-calendar estimates hold out households. Late estimates also hold out the last four events.",
                 "Shading shows pointwise 95% household bootstrap intervals for the late event model.")
    elif "causal_forest" in rankings:
        series = COMPARISON
        band_model = "causal_forest"
        title = "Comparing X-learner and causal forest for CM"
        lines = ("Full-calendar estimates hold out households. Late estimates also hold out the last four events.",
                 "Shading shows pointwise 95% household bootstrap intervals for the late forest curve.")
    else:
        series = SERIES
        band_model = "x_learner"
        title = "Can the X-learner rank households by response to CM?"
        lines = ("Early and late curves use the same ranking trained on early events.",
                 "Shading shows pointwise 95% household bootstrap intervals for the four late events.")
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.10, right=.97, top=.73, bottom=.22, wspace=.28)
    fig.text(.10, .925, title,
             color="#202c3b", fontsize=17, weight="bold")
    for ax, (outcome, title, ylabel) in zip(axes, OUTCOMES, strict=True):
        ax.axhline(0, color="#88929d", lw=1, zorder=1)
        for period, model, label, colour, style in series:
            curve = results[period][outcome]["rankings"][model]["qini"]
            x = np.asarray(curve["fractions"]) * 100
            y = [point["estimate"] for point in curve["gain"]]
            ax.plot(x, y, color=colour, ls=style, lw=2, label=label)
            if period == "late" and model == band_model:
                low, high = np.array([point["ci95"] for point in curve["gain"]]).T
                ax.fill_between(x, low, high, color=colour, alpha=.13, linewidth=0)
        ax.set_title(title, loc="left", fontsize=12)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Households selected (%)")
        ax.set_xlim(0, 100)
        ax.set_xticks(np.arange(0, 101, 25))
        ax.grid(axis="y", color="#e1e7ee")
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(.10, .88),
               ncol=len(series), frameon=False, borderaxespad=0)
    fig.text(.10, .06, "\n".join(lines), color="#526172", fontsize=9)
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.source, args.output)
