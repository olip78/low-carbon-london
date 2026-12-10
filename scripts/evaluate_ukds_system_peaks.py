"""Measure changes in household load during fixed peaks defined using 2012 NESO data."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from evaluate_ukds_load_did import london_start
from evaluate_ukds_tariff_did import SEED, build_panel
from plot_ukds_matched_price_windows import iter_readings

DAY_TYPES = ("weekday", "weekend", "holiday")
HOLIDAYS = pd.to_datetime(["2012-08-27", "2012-12-25", "2012-12-26",
                           "2013-08-26", "2013-12-25", "2013-12-26"])
RANGES = {"weekday": ((7, 12), (16, 22)), "weekend_holiday": ((8, 14), (16, 22))}
WIDTH = 6  # Half-hours
BOOTSTRAPS = 4000


def day_type(dates):
    return np.where(dates.isin(HOLIDAYS), "holiday", np.where(dates.dayofweek >= 5, "weekend", "weekday"))


def profiles(path):
    frame = pd.read_csv(path, usecols=["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ENGLAND_WALES_DEMAND"])
    date = pd.to_datetime(frame["SETTLEMENT_DATE"], format="%d-%b-%Y")
    valid = (date.dt.month >= 7) & (frame.groupby(date)["SETTLEMENT_PERIOD"].transform("size") == 48)
    if frame.loc[valid, "ENGLAND_WALES_DEMAND"].isna().any():
        raise ValueError("Missing England and Wales demand")
    clean = frame.loc[valid].assign(kind=day_type(pd.DatetimeIndex(date[valid])))
    mean = clean.groupby(["kind", "SETTLEMENT_PERIOD"])["ENGLAND_WALES_DEMAND"].mean().unstack()
    return mean.loc[list(DAY_TYPES)]


def choose_windows(profile):
    # Weekend and holiday periods share one predefined window, fit on weekend data only.
    windows = {}
    for kind, ranges in RANGES.items():
        typical = profile.loc["weekday" if kind == "weekday" else "weekend"].to_numpy()
        best = []
        for lo, hi in ranges:
            candidates = range(2 * lo, 2 * hi - WIDTH + 1)
            start = max(candidates, key=lambda x: typical[x : x + WIDTH].mean())
            best.append((start, start + WIDTH))
        windows[kind] = best
    return windows


def build_outcomes(project, panel, windows):
    groups = {}
    days = {}
    for group, period, homes, dates, readings in iter_readings(project, panel):
        local = london_start(dates)
        day = local.normalize()
        counts = pd.Series(day).value_counts()
        complete_days = counts.index[(counts == 48) & (counts.index.month >= 7)
                                      & ~((counts.index.month == 7) & (counts.index.day == 1))]
        full = day.isin(complete_days)
        slot = local.hour * 2 + local.minute // 30
        kind = day_type(day)
        for label in DAY_TYPES:
            selected = full & (kind == label)
            days[period, label] = int(selected.sum() // 48)
            limit = windows["weekday" if label == "weekday" else "weekend_holiday"]
            masks = [(slot >= start) & (slot < end) for start, end in limit]
            pieces = [readings[selected & mask].sum(axis=0) for mask in
                      (*masks, ~(masks[0] | masks[1]))]
            outcomes = np.column_stack(pieces) / days[period, label]
            if not np.isfinite(outcomes).all():
                raise ValueError("Missing readings on the balanced panel")
            groups[group, period, label] = pd.DataFrame(outcomes, index=homes).loc[
                panel.index[panel["group"].eq(group)]
            ].to_numpy()
    return groups, days


def contrast(values):
    # Dimensions: period, group, outcome (morning, evening, outside both).
    totals = values.sum(axis=-1, keepdims=True)
    shares = 100 * values[..., :2] / totals
    both = values[..., :2].sum(axis=-1, keepdims=True)
    metrics = np.concatenate((values, totals, both, shares, shares.sum(axis=-1, keepdims=True)), axis=-1)
    return metrics[1, 1] - metrics[0, 1] - metrics[1, 0] + metrics[0, 0]


def analyze(groups, kind):
    data = [np.stack([groups[g, p, kind] for p in ("pre", "post")]) for g in ("N", "D")]
    means = np.stack([array.mean(axis=1) for array in data], axis=1)
    point = contrast(means)
    rng = np.random.default_rng(SEED)
    values = np.empty((BOOTSTRAPS, len(point)))
    for i in range(BOOTSTRAPS):
        draws = [group[:, rng.integers(group.shape[1], size=group.shape[1])].mean(axis=1) for group in data]
        values[i] = contrast(np.stack(draws, axis=1))
    low, high = np.quantile(values, [.025, .975], axis=0)
    names = ("morning_kwh", "evening_kwh", "outside_kwh", "daily_kwh", "both_peaks_kwh",
             "morning_share_pp", "evening_share_pp", "both_peaks_share_pp")
    return {name: {"estimate": float(p), "ci95": [float(lo), float(hi)]}
            for name, p, lo, hi in zip(names, point, low, high)}


def plot(before, during, windows, output):
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4))
        labels = ("Weekdays", "Weekends", "Bank holidays")
        x = (np.arange(48) + .5) / 2
        for ax, kind, label in zip(axes, DAY_TYPES, labels):
            span = windows["weekday" if kind == "weekday" else "weekend_holiday"]
            for start, end in span:
                ax.axvspan(start / 2, end / 2, color="#e2aa52", alpha=.24, linewidth=0)
            ax.plot(x, before.loc[kind] / 1000, label="2012", color="#285d78", linewidth=2)
            ax.plot(x, during.loc[kind] / 1000, label="2013", color="#a34f77", linewidth=2, linestyle="--")
            ax.set(title=label, xlim=(0, 24), xticks=[0, 6, 12, 18, 24])
            ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
            ax.tick_params(labelsize=8)
        axes[0].set_ylabel("Mean system demand (GW)")
        axes[0].legend(frameon=False, loc="lower right")
        sns.despine(fig=fig)
        fig.suptitle("Electricity demand in England and Wales", fontweight="bold")
        fig.supxlabel("London local time · July–December · shaded periods are fixed peak windows", fontsize=9)
        fig.tight_layout()
        fig.savefig(output, dpi=170)
        plt.close(fig)


def time_label(slot):
    return f"{slot // 2:02d}:{slot % 2 * 30:02d}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--neso", type=Path, required=True)
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    base, trial = [profiles(args.neso / f"{year}.csv") for year in (2012, 2013)]
    windows = choose_windows(base)
    plot(base, trial, windows, args.plot)
    panel, _ = build_panel(args.project)
    groups, days = build_outcomes(args.project, panel, windows)
    summary = {
        "households": panel["group"].value_counts().to_dict(),
        "fixed_windows": {kind: [[time_label(x) for x in span] for span in periods]
                          for kind, periods in windows.items()},
        "independently_selected_2013_windows": {
            kind: [[time_label(x) for x in span] for span in periods]
            for kind, periods in choose_windows(trial).items()
        },
        "days": {kind: {period: days[period, kind] for period in ("pre", "post")} for kind in DAY_TYPES},
        "bootstrap_draws": BOOTSTRAPS,
        "simple_did": {kind: analyze(groups, kind) for kind in DAY_TYPES},
    }
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
