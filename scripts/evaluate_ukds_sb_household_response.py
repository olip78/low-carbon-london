"""Summarize household SB responses relative to matched hours in pre-trial meter profiles."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from build_ukds_daily_features import END as PRE_END, START as PRE_START, iter_household_profiles
from evaluate_ukds_event_ate import END, HALF_HOUR, START, match, measure, outcomes, read_calendar
from evaluate_ukds_event_tlearner import iter_event_outcomes
from evaluate_ukds_load_did import london_start


TAGS = ("H3", "H6", "H12", "L3", "L6", "L12")
MIN_DAYS = 8
MIN_KWH_PER_HOUR = .05
HIST_EDGES = np.arange(-65, 66, 10)
COLORS = {"control": "#567783", "dynamic": "#ab5a3f"}


def historical_profiles(project):
    parts, groups = [], []
    for ids, days, _, readings in iter_household_profiles(project, PRE_START, PRE_END):
        complete = np.isfinite(readings).all(axis=2)
        profiles = []
        for day in range(7):
            valid = complete & (days.dayofweek.to_numpy() == day)
            totals = np.where(valid[..., None], readings, 0).sum(axis=1)
            count = valid.sum(axis=1, keepdims=True)
            profiles.append(np.divide(totals, count, out=np.full_like(totals, np.nan), where=count >= MIN_DAYS))
        parts.append(np.stack(profiles, axis=1))
        groups.extend(ids)
    return pd.Index(groups), np.concatenate(parts)


def reference_kwh(profiles, stamps):
    local = london_start(stamps)
    slot = local.hour * 2 + local.minute // 30
    return profiles[:, local.dayofweek, slot].sum(axis=1)


def distribution(relative, change, reference, tag):
    group = {"households": int(len(relative))}
    quantiles = [.1, .25, .5, .75, .9]
    group.update({
        "reference_kwh_median": float(np.median(reference)),
        "change_kwh_mean": float(change.mean()),
        "change_percent_mean": float(relative.mean()),
        "change_percent_quantiles_p10_p25_p50_p75_p90": np.quantile(relative, quantiles).tolist(),
        "change_percent_weighted_by_reference_kwh": float(100 * change.sum() / reference.sum()),
        "share_in_expected_direction": float(np.mean(relative < 0 if tag.startswith("H") else relative > 0)),
        "histogram_percent": (100 * np.histogram(relative, np.r_[-np.inf, HIST_EDGES, np.inf])[0] / len(relative)).tolist(),
    })
    return group


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    sb = json.loads((output / "sb-window-aipw.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    common = outcomes(readings, events).dropna()
    homes = common.index
    treated = homes.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if household_counts != prior["households"]:
        raise ValueError("Unexpected change to the ATE household sample")

    hist_ids, profiles = historical_profiles(project)
    positions = hist_ids.get_indexer(homes)
    if (positions < 0).any():
        raise ValueError("A household is missing from the historical meter universe")
    profiles = profiles[positions]
    responses, references = ({tag: [] for tag in TAGS} for _ in range(2))
    for (_, windows, _), (meta, delta) in zip(events, iter_event_outcomes(readings.loc[:, homes], events), strict=True):
        tag = meta["tag"]
        if tag in responses:
            responses[tag].append(delta[0])
            references[tag].append(reference_kwh(profiles, windows[0]))

    summary = {}
    for tag in TAGS:
        hours = int(tag[1:])
        if len(responses[tag]) != sb["strata"][tag]["events"]:
            raise ValueError("Unexpected change to the event sample")
        response = np.mean(responses[tag], axis=0)
        np.testing.assert_allclose(response[treated].mean() - response[~treated].mean(),
                                   sb["strata"][tag]["raw_kwh"], atol=1e-10)
        baseline = np.mean(references[tag], axis=0)
        valid = np.isfinite(baseline) & (baseline >= hours * MIN_KWH_PER_HOUR)
        groups = {}
        for label, mask in (("dynamic", treated), ("control", ~treated)):
            use = mask & valid
            groups[label] = distribution(100 * response[use] / baseline[use], response[use], baseline[use], tag)
            groups[label]["excluded_incomplete_2012_profile"] = int((mask & ~np.isfinite(baseline)).sum())
            groups[label]["excluded_low_2012_denominator"] = int((mask & np.isfinite(baseline) & ~valid).sum())
        summary[tag] = {"events": len(responses[tag]), "hours": hours, "groups": groups}
    return {
        "base_calendar_window": [PRE_START, PRE_END], "minimum_baseline_days_per_weekday": MIN_DAYS,
        "minimum_baseline_kwh_per_hour": MIN_KWH_PER_HOUR, "full_households": household_counts,
        "histogram_cutpoints_percent": HIST_EDGES.tolist(), "strata": summary,
    }


def plot(summary, output):
    fig, grid = plt.subplots(2, 3, figsize=(12.7, 7.0), sharex=True, sharey=True, facecolor="#f5f7fa")
    fig.subplots_adjust(left=.105, right=.97, top=.78, bottom=.14, wspace=.16, hspace=.45)
    ink, muted = "#233248", "#536174"
    edges = np.r_[HIST_EDGES[0] - 10, HIST_EDGES, HIST_EDGES[-1] + 10]
    for ax, tag in zip(grid.flat, TAGS):
        row = summary["strata"][tag]
        for group in ("control", "dynamic"):
            ax.stairs(row["groups"][group]["histogram_percent"], edges,
                      color=COLORS[group], lw=1.6, alpha=.92)
        ax.axvline(0, color="#8192a5", ls="--", lw=.9, zorder=0)
        ax.set(title=f"{row['hours']} h  ·  {row['events']} events",
               xlim=(edges[0], edges[-1]), xticks=[-70, -40, 0, 40, 70],
               xticklabels=["<−65", "−40", "0", "+40", ">+65"], ylim=(0, None))
        ax.set_facecolor("#f5f7fa")
        ax.grid(axis="y", alpha=.28)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9, colors=muted)
        ax.set_axisbelow(True)
    maximum = max(max(row["groups"][group]["histogram_percent"]) for row in summary["strata"].values()
                  for group in COLORS)
    grid[0, 0].set_ylim(0, maximum * 1.12)
    grid[0, 0].set_ylabel("SB high-price signals", fontsize=11, color=ink)
    grid[1, 0].set_ylabel("SB low-price signals", fontsize=11, color=ink)
    fig.text(.105, .94, "How household responses to SB signals vary", fontsize=18, fontweight="bold", color=ink)
    fig.text(.105, .895, "Each line shows the percentage of households in each response bin",
             fontsize=10, color=muted)
    fig.legend([Line2D([], [], color=COLORS[group], lw=2) for group in COLORS],
               ["Flat tariff", "Dynamic tariff"], loc="upper left", bbox_to_anchor=(.098, .88),
               ncol=2, frameon=False, fontsize=10)
    fig.supxlabel("Change in event-window use (% of that household’s 2012 use in comparable hours)",
                 fontsize=10, y=.072, color=muted)
    fig.text(.105, .03, "Event use is compared with matching no-signal days in 2013. "
                        "The outer bins include all responses beyond the marked limits.",
             fontsize=8.5, color=muted)
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    summary = evaluate(args.project)
    plot(summary, args.figure)
    print(json.dumps(summary, indent=2, allow_nan=False))
