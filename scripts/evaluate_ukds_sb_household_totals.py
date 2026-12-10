"""Plot household-level cumulative changes across all matched SB signal windows."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from evaluate_ukds_event_ate import END, HALF_HOUR, START, match, measure, outcomes, read_calendar
from evaluate_ukds_event_tlearner import iter_event_outcomes
from evaluate_ukds_sb_household_response import COLORS


KINDS = ("sb_high", "sb_low")


def evaluate(project):
    prior = json.loads((project / "output" / "eda" / "event-tlearner.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    homes = outcomes(readings, events).dropna().index
    treated = homes.str.startswith("D")
    if {"dynamic": int(treated.sum()), "control": int((~treated).sum())} != prior["households"]:
        raise ValueError("Unexpected change to the household sample")
    responses = {kind: [] for kind in KINDS}
    hours = {kind: 0. for kind in KINDS}
    for meta, delta in iter_event_outcomes(readings.loc[:, homes], events):
        kind = meta["kind"]
        if kind in responses:
            responses[kind].append(delta[0])
            hours[kind] += meta["window_hours"][0]

    totals, summary = {}, {}
    for kind in KINDS:
        change = np.sum(responses[kind], axis=0)
        totals[kind] = {"control": change[~treated], "dynamic": change[treated]}
        difference = change[treated].mean() - change[~treated].mean()
        np.testing.assert_allclose(difference / len(responses[kind]),
                                   prior["observed_difference"][f"{kind}_signal_kwh"], atol=1e-10)
        summary[kind] = {
            "events": len(responses[kind]), "signal_hours": hours[kind],
            "difference_in_means_kwh": float(difference),
            "groups": {
                group: {"households": int(len(y)), "mean_kwh": float(y.mean()),
                        "p10_p50_p90_kwh": np.quantile(y, [.1, .5, .9]).tolist()}
                for group, y in totals[kind].items()
            },
        }
    return totals, summary


def plot(totals, summary, output):
    central_limits = [np.quantile(np.abs(y), .95) for groups in totals.values() for y in groups.values()]
    outer = int(10 * np.ceil(max(central_limits) / 10))
    width = 5
    inner_edges = np.linspace(-outer, outer, 2 * (outer // width) + 1)
    padding = inner_edges[1] - inner_edges[0]
    display_edges = np.r_[inner_edges[0] - padding, inner_edges, inner_edges[-1] + padding]
    bins = np.r_[-np.inf, inner_edges, np.inf]
    fig, grid = plt.subplots(1, 2, figsize=(11.6, 4.9), sharex=True, sharey=True, facecolor="#f5f7fa")
    fig.subplots_adjust(left=.095, right=.97, top=.73, bottom=.22, wspace=.17)
    ink, muted = "#233248", "#536174"
    for ax, kind, title in zip(grid, KINDS, ("SB high-price signals", "SB low-price signals")):
        row = summary[kind]
        for group, y in totals[kind].items():
            shares = 100 * np.histogram(y, bins)[0] / len(y)
            ax.stairs(shares, display_edges, color=COLORS[group], lw=1.6)
            row["groups"][group]["outer_bins_percent"] = [float(shares[0]), float(shares[-1])]
        ax.axvline(0, color="#8192a5", ls="--", lw=.9, zorder=0)
        ax.set(title=f"{title}  ·  {row['events']} events",
               xlim=(display_edges[0], display_edges[-1]),
               xticks=[-outer - padding / 2, -outer / 2, 0, outer / 2, outer + padding / 2],
               xticklabels=[f"<−{outer}", f"−{outer / 2:g}", "0", f"+{outer / 2:g}", f">+{outer}"])
        ax.set_facecolor("#f5f7fa")
        ax.grid(axis="y", alpha=.28)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=muted)
        ax.set_axisbelow(True)
    grid[0].set_ylabel("Households (%)", fontsize=10, color=muted)
    fig.text(.095, .94, "Cumulative household response to SB signals", fontsize=18, fontweight="bold", color=ink)
    fig.text(.095, .88, "All durations combined  ·  Sum across signalled hours in 2013", fontsize=10, color=muted)
    fig.legend([Line2D([], [], color=COLORS[group], lw=2) for group in ("control", "dynamic")],
               ["Flat tariff", "Dynamic tariff"], loc="upper left", bbox_to_anchor=(.088, .853),
               ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Total change in electricity use per household (kWh)", fontsize=10, y=.106, color=muted)
    fig.text(.095, .043, "Changes are relative to matching no-signal days. The two outer bins include the full tails.",
             fontsize=8.5, color=muted)
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)
    return outer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    totals, summary = evaluate(args.project)
    outer = plot(totals, summary, args.figure)
    print(json.dumps({"outer_bin_limit_kwh": outer, "signals": summary}, indent=2, allow_nan=False))
