"""Show held-out quartile effects and Qini curves for SB uplift models."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


MODELS = (
    ("x_learner", "X-learner", "#9b4562"),
    ("dr_learner", "DR-learner", "#397384"),
    ("causal_forest", "Causal forest", "#69559c"),
    ("historical_window_load", "Historical load", "#6f6650"),
)


R_MODELS = (
    MODELS[0],
    ("r_household", "R-learner · household", "#69559c"),
    ("r_event_separate", "R-learner · separate events", "#397384"),
    ("r_event_pooled", "R-learner · pooled events", "#47754e"),
)


POOLED_MODELS = (
    ("x_learner", "X-learner · household", "#c48a9c"),
    ("x_event_pooled", "X-learner · pooled events", "#792844"),
    ("causal_forest", "Forest · household", "#a095bf"),
    ("forest_event_pooled", "Forest · pooled events", "#513c85"),
)


def plot(source, output):
    results = json.loads(source.read_text())["results"]
    rankings = next(iter(results.values()))["rankings"]
    pooled = "r_event_pooled" in rankings
    pooled_x_forest = "forest_event_pooled" in rankings
    if pooled_x_forest:
        model_options = POOLED_MODELS
        band_model = "forest_event_pooled"
    elif pooled:
        model_options = R_MODELS
        band_model = "r_event_pooled"
    else:
        model_options = MODELS
        band_model = "causal_forest" if "causal_forest" in rankings else None
    models = [model for model in model_options if model[0] in rankings]
    title = ("Does pooling events improve SB uplift rankings?" if pooled or pooled_x_forest
             else "Can we rank households by their response to SB signals?")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.7))
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.10, right=.97, top=.80, bottom=.12, hspace=.55, wspace=.32)
    fig.text(.10, .943, title,
             fontsize=18, weight="bold", color="#202c3b")
    fig.legend(handles=[Line2D([], [], color=color, marker="o", label=label) for _, label, color in models],
               loc="upper left", bbox_to_anchor=(.10, .91), ncol=len(models), frameon=False, borderaxespad=0)
    if band_model:
        band_label = next(label for model, label, _ in models if model == band_model)
        band_note = f"The shaded band is for {band_label}."
    else:
        band_note = "Shaded bands show 95% intervals."
    fig.text(.10, .025, "Effects are per event. Positive means lower use at a high price and higher use at a low price."
             f"\nError bars show pointwise 95% household intervals. {band_note}",
             fontsize=8.5, color="#526172")
    for row, ((_, response), title) in enumerate(zip(results.items(), ("High-price signals", "Low-price signals"), strict=True)):
        quartiles, qini = axes[row]
        benefit = response["average_benefit"]["estimate"]
        quartiles.axhline(benefit, color="#7b8691", ls="--", lw=1, label="Overall effect")
        qini.axhline(0, color="#7b8691", ls="--", lw=1, label="Random targeting")
        for model_index, (name, _, color) in enumerate(models):
            fit = response["rankings"][name]
            estimates = [g["benefit_kwh"] for g in fit["quartiles_strongest_to_weakest"]]
            point = np.array([s["estimate"] for s in estimates])
            lo, hi = np.array([s["ci95"] for s in estimates]).T
            quartiles.errorbar(np.arange(4) + (model_index - (len(models) - 1) / 2) * .17, point, yerr=[point - lo, hi - point],
                               fmt="o", ms=4, capsize=2, color=color)
            curve = fit["qini"]
            x = np.asarray(curve["fractions"]) * 100
            point = [p["estimate"] for p in curve["gain"]]
            lo, hi = np.array([p["ci95"] for p in curve["gain"]]).T
            style = "--" if pooled_x_forest and name in ("x_learner", "causal_forest") else "-"
            qini.plot(x, point, color=color, lw=1.6, ls=style)
            if band_model is None or name == band_model:
                qini.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
        quartiles.set_xticks(range(4), ["Top 25%", "25–50%", "50–75%", "Bottom 25%"])
        quartiles.set_title(f"{title} · Effect by rank", loc="left", fontsize=11)
        quartiles.set_ylabel("kWh per selected household")
        quartiles.legend(loc="best", frameon=False, fontsize=8)
        qini.set_title(f"{title} · Qini", loc="left", fontsize=11)
        qini.set_xlabel("Households selected (%)")
        qini.set_ylabel("Extra kWh per eligible household")
        qini.legend(loc="best", frameon=False, fontsize=8)
        for ax in (quartiles, qini):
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
