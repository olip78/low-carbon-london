"""Plot the annual Low Carbon London signal calendar and three actual tariff days."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from evaluate_ukds_load_did import london_start, trial_day

LOW = .0399
BASE = .1176
HIGH = .672
BLUE = "#3e788a"
PINK = "#a34f68"
PURPLE = "#7466a3"
INK = "#222c39"
MUTED = "#536172"
COLORS = {LOW: BLUE, BASE: "#e1e6eb", HIGH: PINK}
EXAMPLES = (
    ("2013-02-11", "H3", "SB · High-price event", "11 February"),
    ("2013-02-05", "L6", "SB · Low-price event", "5 February"),
    ("2013-11-26", "CM", "CM · Low → High → Low", "26 November"),
)


def read_calendar(project):
    raw = pd.read_csv(project / "data/processed/ukds-7857/tariff_intervals.csv", parse_dates=["gmt_end"])
    local = london_start(raw["gmt_end"])
    schedule = raw.assign(local=local, day=trial_day(local))
    schedule = schedule[schedule["day"].dt.year.eq(2013)].copy()
    if not schedule["Price"].isin(COLORS).all() or schedule["gmt_end"].duplicated().any():
        raise ValueError("Invalid trial tariff schedule")
    return schedule


def plot_annual(schedule, output):
    tags = schedule.dropna(subset=["Event_tags"]).groupby("day")["Event_tags"].unique()
    if tags.map(len).ne(1).any():
        raise ValueError("Unexpected overlap of event types on the same trial day")
    tags = tags.str[0]
    tracks = (("SB · high-price days", tags.str.startswith("H"), PINK),
              ("SB · low-price days", tags.str.startswith("L"), BLUE),
              ("CM · low–high–low days", tags.eq("CM"), PURPLE))
    if sum(match.sum() for _, match, _ in tracks) != len(tags):
        raise ValueError("Unrecognised event tags")

    fig, ax = plt.subplots(figsize=(11, 3.65), facecolor="#f4f6fa")
    fig.subplots_adjust(left=.245, right=.985, top=.75, bottom=.26)
    for y, (label, match, color) in zip((2, 1, 0), tracks):
        days = tags.index[match]
        ax.axhspan(y - .30, y + .30, color=color, alpha=.07, linewidth=0)
        ax.vlines(days, y - .23, y + .23, color=color, linewidth=1.6)
        ax.text(-.025, y, f"{label}\n{len(days)} days", va="center", ha="right",
                transform=ax.get_yaxis_transform(), fontsize=9, color=color, fontweight="bold")
    ax.set(xlim=(pd.Timestamp("2013-01-01"), pd.Timestamp("2014-01-01")), ylim=(-.55, 2.55), yticks=[])
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonthday=15))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    for boundary in pd.date_range("2013-02-01", "2013-12-01", freq="MS"):
        ax.axvline(boundary, color="#e1e6eb", linewidth=.8, zorder=0)
    ax.tick_params(axis="x", colors=MUTED, length=0, pad=9)
    sns.despine(ax=ax, left=True, bottom=True)
    fig.text(.05, .91, "Price signals across the 2013 trial", fontsize=17, fontweight="bold", color=INK)
    fig.text(.05, .07, "Each mark is one trial day. Consecutive CM days appear as separate marks.",
             fontsize=9, color=MUTED)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_examples(schedule, output):
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor="#f4f6fa")
    fig.subplots_adjust(left=.26, right=.975, top=.73, bottom=.22)
    for y, (date, tag, title, display_date) in zip((2, 1, 0), EXAMPLES):
        rows = schedule[schedule["day"].eq(pd.Timestamp(date))]
        if len(rows) != 48 or set(rows["Event_tags"].dropna()) != {tag}:
            raise ValueError(f"Unexpected calendar for example {date}")
        prices = rows["Price"].to_numpy()
        blocks = np.split(prices, np.flatnonzero(prices[1:] != prices[:-1]) + 1)
        if tag == "CM" and [block[0] for block in blocks] != [LOW, HIGH, LOW]:
            raise ValueError("Invalid CM example")
        left = 0
        for block in blocks:
            duration = len(block) / 2
            price = block[0]
            ax.barh(y, duration, left=left, height=.54, color=COLORS[price],
                    edgecolor="white", linewidth=.8)
            label = {BASE: "Base", LOW: "Low", HIGH: "High"}[price]
            if duration >= 2.5:
                ax.text(left + duration / 2, y, label, ha="center", va="center",
                        color=INK if price == BASE else "white", fontsize=9, fontweight="bold")
            left += duration
        ax.text(-.022, y + .09, title, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(-.022, y - .11, display_date + " 2013", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9, color=MUTED)

    ticks = [0, 3, 6, 9, 12, 15, 18, 21, 24]
    ax.set(xlim=(0, 24), ylim=(-.55, 2.55), yticks=[])
    ax.set_xticks(ticks, [f"{(5 + hour) % 24:02d}:00" for hour in ticks])
    ax.tick_params(axis="x", length=0, colors=MUTED, pad=9, labelsize=9)
    sns.despine(ax=ax, left=True, bottom=True)
    fig.text(.05, .91, "How price signals changed the daily tariff", fontsize=17, fontweight="bold", color=INK)
    swatches = [Patch(color=COLORS[price], label=f"{name} · {price * 100:.2f} p/kWh")
                for name, price in (("Base", BASE), ("High", HIGH), ("Low", LOW))]
    fig.legend(handles=swatches, frameon=False, loc="upper left", bbox_to_anchor=(.05, .865),
               ncols=3, fontsize=9, borderaxespad=0)
    fig.text(.05, .065, "London local time. Each trial day starts at 05:00 and ends at 05:00 the following day.",
             fontsize=9, color=MUTED)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    schedule = read_calendar(args.project)
    plot_annual(schedule, args.output_dir / "tariff-signals-2013.png")
    plot_examples(schedule, args.output_dir / "tariff-signal-examples.png")


if __name__ == "__main__":
    main()
