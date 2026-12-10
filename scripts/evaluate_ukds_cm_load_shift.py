"""Estimate and plot the CM load shift across the three tariff windows."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from evaluate_ukds_ate_report import boosted_nuisance, household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, METHODS, START, SEED, interval, match, measure, outcomes, read_calendar
from evaluate_ukds_event_ate_benchmark import compare


WINDOWS = (
    ("cm_before_kwh", "Low-price window before"),
    ("cm_signal_kwh", "High-price window"),
    ("cm_after_kwh", "Low-price window after"),
)
TOTAL = "cm_net_kwh"


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())["full_sample"]
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")

    frame, history, _, _, _, _ = household_features(project, outcomes(measure(project, dates, events), events))
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "flat": int((~treated).sum())}
    if counts != reference["households"] or history != reference["features"]["history"]:
        raise ValueError("Unexpected household or feature coverage")

    keys = [key for key, _ in WINDOWS]
    y = frame[[*keys, "cm_share_pp"]].to_numpy()
    fit = boosted_nuisance(frame[history], y, treated)
    raw, _, adjusted, draws = compare(y, treated, [fit])
    index = METHODS.index("aipw")
    aipw, aipw_draws = adjusted[0, index, :len(keys)], draws[:, 0, index, :len(keys)]
    raw = raw[:len(keys)]
    np.testing.assert_allclose(raw, [prior["observed_difference"][key] for key in keys], atol=1e-10)
    high = reference["outcomes"]["cm_signal_kwh"]["history"]["aipw"]
    np.testing.assert_allclose(aipw[1], high["estimate"], atol=1e-10)
    np.testing.assert_allclose(np.quantile(aipw_draws[:, 1], [.025, .975]), high["ci95"], atol=1e-10)
    values = {key: {"aipw": interval(point, sample), "unadjusted": float(unadjusted)}
              for key, point, sample, unadjusted in zip(keys, aipw, aipw_draws.T, raw, strict=True)}
    values[TOTAL] = {"aipw": interval(aipw.sum(), aipw_draws.sum(axis=1)), "unadjusted": float(raw.sum())}
    return {"households": counts, "events": [meta for meta, _, _ in events if meta["kind"] == "cm"],
            "features": history, "bootstrap_draws": BOOTSTRAPS, "seed": SEED,
            "units": "kWh per household per CM event",
            "interval_method": "Paired, tariff-stratified household bootstrap conditional on the observed calendar and fitted nuisance models",
            "estimand": "Mean dynamic-minus-flat tariff effect on event minus matched no-signal consumption",
            "results": values}


def plot(result, output, *, subtitle="Dynamic tariff effect across 13 Constraint Management events"):
    labels = (*WINDOWS, (TOTAL, "Entire CM episode"))
    rows = [result["results"][key]["aipw"] for key, _ in labels]
    fig, ax = plt.subplots(figsize=(8.6, 4.1))
    fig.patch.set_facecolor("#f2f5f9")
    ax.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.30, right=.95, top=.73, bottom=.26)
    fig.text(.07, .91, "Where did electricity use change during CM events?",
             fontsize=17, weight="bold", color="#202c3b")
    fig.text(.07, .83, subtitle,
             fontsize=10, color="#516171")
    ax.axhline(.5, color="#cbd3dd", lw=.9)
    ax.axvline(0, color="#697686", lw=1.1, ls="--")
    positions = [4, 3, 2, 0]
    for position, row, color in zip(positions, rows, ("#33726e", "#8d3759", "#33726e", "#263854"), strict=True):
        point = row["estimate"]
        lo, hi = row["ci95"]
        ax.errorbar(point, position, xerr=[[point - lo], [hi - point]], fmt="o",
                    capsize=3, color=color, markersize=6.5, lw=1.7)
        ax.annotate(f"{point:+.2f}", (point, position), xytext=(0, 8),
                    textcoords="offset points", ha="center", color=color, fontsize=9, weight="bold")
    ax.set_yticks(positions, [label for _, label in labels])
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.set_ylim(-.45, 4.65)
    ax.set_xlabel("Change in kWh per household per event")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(axis="x", color="#dce4ed", linewidth=.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.07, .075, "Dots show AIPW estimates. Bars show 95% household bootstrap intervals."
             "\nThe total combines all three windows within each bootstrap draw.",
             fontsize=8.5, color="#516171")
    fig.savefig(output, dpi=220, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.project)
    plot(result, args.output.with_suffix(".png"))
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
