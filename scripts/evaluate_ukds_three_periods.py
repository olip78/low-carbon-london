"""Compare household load in evening peak, base, and low-demand periods."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Rectangle

from evaluate_ukds_load_did import london_start
from evaluate_ukds_system_peaks import DAY_TYPES, day_type, profiles, time_label
from evaluate_ukds_tariff_did import SEED, build_panel
from plot_ukds_matched_price_windows import iter_readings

PERIODS = ("peak", "base", "low")
EVENING = np.arange(33, 39)
BOOTSTRAPS = 4000


def period_slots(profile):
    slots = {}
    for kind in ("weekday", "weekend"):
        demand = profile.loc[kind].to_numpy()
        candidates = np.setdiff1d(np.arange(48), EVENING)
        low = np.sort(candidates[np.argsort(demand[candidates], kind="stable")[:16]])
        base = np.setdiff1d(candidates, low)
        slots[kind] = {"peak": EVENING, "base": base, "low": low}
    slots["holiday"] = slots["weekend"]
    return slots


def build_outcomes(project, panel, calendars):
    results, days = {}, {}
    for group, period, _, dates, readings in iter_readings(project, panel):
        local = london_start(dates)
        day = local.normalize()
        counts = pd.Series(day).value_counts()
        complete = counts.index[(counts == 48) & (counts.index.month >= 7)
                                & ~((counts.index.month == 7) & (counts.index.day == 1))]
        full = day.isin(complete)
        half_hour = local.hour * 2 + local.minute // 30
        kind = day_type(day)
        parts = {}
        for label in DAY_TYPES:
            selected = full & (kind == label)
            days[period, label] = int(selected.sum() // 48)
            parts[label] = np.column_stack([
                readings[selected & np.isin(half_hour, slots)].sum(axis=0)
                for slots in calendars[label].values()
            ])
        parts["all_days"] = sum(parts[label] for label in DAY_TYPES)
        days[period, "all_days"] = len(complete)
        if not all(np.isfinite(part).all() for part in parts.values()):
            raise ValueError("Missing or infinite readings in complete panel")
        np.testing.assert_allclose(parts["all_days"].sum(axis=1), readings[full].sum(axis=0))
        for label, totals in parts.items():
            results[group, period, label] = totals / days[period, label]
    return results, days


def effect(means):
    shares = 100 * means / means.sum(axis=-1, keepdims=True)
    stats = np.concatenate((means, means.sum(axis=-1, keepdims=True), shares), axis=-1)
    return stats[1, 1] - stats[1, 0] - stats[0, 1] + stats[0, 0]


def comparisons(outcomes, label):
    values = [np.stack([outcomes[group, period, label] for period in ("pre", "post")])
              for group in ("N", "D")]
    means = np.stack([value.mean(axis=1) for value in values])
    point = effect(means)
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, len(point)))
    for i in range(BOOTSTRAPS):
        selected = [value[:, rng.integers(value.shape[1], size=value.shape[1])].mean(axis=1) for value in values]
        draws[i] = effect(np.stack(selected))
    intervals = np.quantile(draws, [.025, .975], axis=0).T
    keys = [*(f"{key}_kwh" for key in PERIODS), "total_kwh", *(f"{key}_share_pp" for key in PERIODS)]
    return {
        "groups": {
            group: {period: {"mean_kwh_per_household_day": row.tolist(),
                             "share_of_daily_kwh_pct": (100 * row / row.sum()).tolist()}
                    for period, row in zip(("pre", "post"), block)}
            for group, block in zip(("N", "D"), means)
        },
        "did": {key: {"estimate": float(p), "ci95": bounds.tolist()}
                for key, p, bounds in zip(keys, point, intervals)},
    }


def plot(summary, output):
    segments = (
        ("Evening peak", "white"),
        ("Base", "#202c3b"),
        ("Low demand", "#202c3b"),
    )
    groups = ("N", "D")
    palettes = (
        ("#4c687b", "#dce6ec", "#a4b9c7"),
        ("#805469", "#efe1e7", "#c5a5b4"),
    )
    positions = np.array([-.27, .27])
    ink, muted = "#202c3b", "#516173"

    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0", "text.color": ink,
                                      "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink}):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9.8, 5.1), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.095, right=.97, top=.81, bottom=.16, wspace=.43)
        for ax, period, heading in zip(axes, ("pre", "post"), ("Jul–Dec 2012", "Jul–Dec 2013")):
            shares = np.array([summary[group][period]["share_of_daily_kwh_pct"] for group in groups])
            bottoms = np.zeros(len(groups))
            for i, (values, (_, text_color)) in enumerate(zip(shares.T, segments)):
                colors = [palette[i] for palette in palettes]
                bars = ax.bar(positions, values, bottom=bottoms, width=.45, color=colors,
                              edgecolor="white", linewidth=.7, zorder=3)
                ax.bar_label(bars, labels=[f"{value:.2f}%" for value in values], label_type="center",
                             color=text_color, fontsize=11, fontweight="bold")
                bottoms += values

            ax.set_title(heading, pad=10, fontsize=12, fontweight="bold")
            ax.set(ylim=(0, 100), xlim=(-.72, .72))
            ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
            ax.set_xticks(positions, ["Control group", "Experimental group"])
            for label, palette in zip(ax.get_xticklabels(), palettes):
                label.set_color(palette[0])
                label.set_fontweight("bold")
            ax.tick_params(axis="both", labelsize=9)
            ax.grid(axis="x", visible=False)
            sns.despine(ax=ax, left=True, bottom=True)

        fig.suptitle("Share of electricity use by demand period",
                     x=.095, y=.96, ha="left", fontsize=17, fontweight="bold", color=ink)
        all_shares = np.array([summary[group][period]["share_of_daily_kwh_pct"]
                               for group in groups for period in ("pre", "post")])
        typical = all_shares.mean(axis=0)
        centers = (np.cumsum(typical) - typical / 2) / 100
        left, right = (ax.get_position() for ax in axes)
        legend_x = (left.x1 + right.x0) / 2
        for i, ((label, _), center) in enumerate(zip(segments, centers)):
            y = left.y0 + left.height * center
            for offset, palette in zip((-.013, .001), palettes):
                fig.add_artist(Rectangle((legend_x + offset, y + .018), .012, .018,
                                         transform=fig.transFigure, color=palette[i], linewidth=0))
            fig.text(legend_x, y - .005, label, ha="center", va="top",
                     fontsize=9, color=ink, fontweight="bold")
        fig.text(.095, .045, "Shares use all 24 hours · Evening peak: 16:30–19:30 London time",
                 fontsize=9, color=muted)
        fig.savefig(output, dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    calendars = period_slots(profiles(args.project / "data/raw/neso/2012.csv"))
    panel, _ = build_panel(args.project)
    outcomes, days = build_outcomes(args.project, panel, calendars)
    summary = {
        "period_order": PERIODS,
        "households": panel["group"].value_counts().to_dict(),
        "slot_starts_london": {kind: {key: [time_label(slot) for slot in slots]
                                     for key, slots in parts.items()} for kind, parts in calendars.items()},
        "bootstrap_draws": BOOTSTRAPS,
        "results": {label: {"days": {p: days[p, label] for p in ("pre", "post")},
                            **comparisons(outcomes, label)} for label in ("all_days", *DAY_TYPES)},
    }
    plot(summary["results"]["all_days"]["groups"], args.plot)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
