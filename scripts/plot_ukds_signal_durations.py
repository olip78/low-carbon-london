"""Plot the lengths of SB and CM price windows in the 2013 tariff calendar."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import MaxNLocator

from plot_ukds_tariff_signals import BLUE, HIGH, INK, LOW, MUTED, PINK, read_calendar


def distributions(schedule):
    lengths = {key: Counter() for key in ("sb_high", "sb_low", "cm_high", "cm_low_before",
                                         "cm_low_after", "cm_low_total")}
    cm_days = []
    for day, rows in schedule.dropna(subset="Event_tags").groupby("day"):
        tag, = rows["Event_tags"].unique()
        if tag == "CM":
            high = rows.loc[rows["Price"].eq(HIGH), "gmt_end"]
            low = rows.loc[rows["Price"].eq(LOW), "gmt_end"]
            before = low.lt(high.min()).sum() / 2
            after = low.gt(high.max()).sum() / 2
            if (not len(high) or not before or not after or 2 * (before + after) != len(low)
                    or len(high) + len(low) != len(rows)):
                raise ValueError(f"Unexpected CM sequence on {day}")
            for key, value in (("cm_high", len(high) / 2), ("cm_low_before", before),
                               ("cm_low_after", after), ("cm_low_total", before + after)):
                lengths[key][value] += 1
            cm_days.append(day)
        else:
            direction = tag[0]
            hours = len(rows) / 2
            if direction not in ("H", "L") or hours != int(tag[1:]):
                raise ValueError(f"Event length differs from its tag on {day}")
            price = HIGH if direction == "H" else LOW
            if not rows["Price"].eq(price).all():
                raise ValueError(f"Unexpected SB price on {day}")
            lengths["sb_high" if direction == "H" else "sb_low"][hours] += 1
    dates = pd.Series(cm_days).sort_values()
    episodes = dates.groupby(dates.diff().ne(pd.Timedelta(days=1)).cumsum()).size()
    return lengths, episodes.value_counts().sort_index().to_dict()


def plot(histograms, specs, title, footnote, ylabel, output):
    n = len(specs)
    fig, axes = plt.subplots(1, n, sharex=True, sharey=True, figsize=(4.0 * n, 3.6), facecolor="#f4f6fa")
    fig.subplots_adjust(left=.085, right=.965, top=.73, bottom=.25, wspace=.14)
    all_hours = sorted({key for name, _, _ in specs for key in histograms[name]})
    ymax = max(max(histograms[name].values()) for name, _, _ in specs)
    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        for ax, (name, label, color) in zip(axes, specs):
            counts = histograms[name]
            hours = sorted(counts)
            bars = ax.bar(hours, [counts[x] for x in hours], width=.72, color=color, zorder=3)
            ax.bar_label(bars, padding=4, color=INK, fontsize=9, fontweight="bold")
            ax.set_facecolor("white")
            ax.set_title(f"{label} · n = {sum(counts.values())}", loc="left", fontsize=11, color=INK)
            ax.set_xlim(0, max(all_hours) + 1.4)
            ax.set_ylim(0, ymax * 1.18)
            ax.set_xticks(all_hours, [f"{value:g}" for value in all_hours])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.grid(axis="y", color="#e6eaf0", linewidth=.8)
            ax.tick_params(axis="both", labelsize=8, length=0, colors=MUTED)
            sns.despine(ax=ax, left=True, bottom=True)
        axes[0].set_ylabel(ylabel, fontsize=9, color=INK)
        fig.suptitle(title, x=.085, y=.93, ha="left", fontsize=17, fontweight="bold", color=INK)
        fig.supxlabel("Window length (hours)", y=.11, fontsize=9, color=INK)
        fig.text(.085, .035, footnote, fontsize=8.5, color=MUTED)
        fig.savefig(output, dpi=185)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    lengths, episodes = distributions(read_calendar(args.project))
    plot(lengths, (("sb_high", "High-price window", PINK), ("sb_low", "Low-price window", BLUE)),
         "SB signal duration in 2013", "Full tariff calendar · one window per SB event",
         "Number of events", args.output_dir / "sb-signal-durations.png")
    plot(lengths, (("cm_low_before", "Low price before", BLUE), ("cm_high", "High price", PINK),
                   ("cm_low_after", "Low price after", BLUE)),
         "CM window duration in 2013",
         "One observation per CM day and window · consecutive days may belong to one episode",
         "Number of CM days", args.output_dir / "cm-signal-durations.png")
    print(json.dumps({"window_days_by_hours": {name: dict(sorted(counts.items()))
                                             for name, counts in lengths.items()},
                      "cm_episodes_by_days": episodes}, indent=2))


if __name__ == "__main__":
    main()
