"""Plot observed energy use in matched high- and low-price windows."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from build_ukds_daily_features import HALF_HOUR, load_window, interpolate_short_gaps
from evaluate_ukds_tariff_did import build_panel


def windows(project, offset_days=364):
    prices = pd.read_csv(project / "data/processed/ukds-7857/tariff_intervals.csv", parse_dates=["gmt_end"])
    after = prices["gmt_end"] - HALF_HOUR
    eligible = after.between("2013-07-01", "2013-12-31 23:30") & prices["Price"].isin([0.672, 0.0399])
    local = after[eligible].dt.tz_localize("UTC").dt.tz_convert("Europe/London").dt.tz_localize(None)
    before = (local - pd.Timedelta(days=offset_days)).dt.tz_localize(
        "Europe/London", ambiguous="NaT", nonexistent="NaT"
    ).dt.tz_convert("UTC").dt.tz_localize(None)
    valid = before.between("2012-07-01", "2012-12-31 23:30")
    frame = pd.DataFrame({
        "pre": before[valid] + HALF_HOUR,
        "post": prices.loc[valid.index[valid], "gmt_end"],
        "high": prices.loc[valid.index[valid], "Price"].eq(0.672),
    })
    if not frame["pre"].is_unique or not frame["post"].is_unique:
        raise ValueError("Matched windows must be one-to-one")
    return frame, int(eligible.sum() - valid.sum())


def iter_readings(project, panel):
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group in ("N", "D"):
            homes = panel.index[panel["group"].eq(group)]
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group.lower()}.csv")]
            for period, start, end in (
                ("pre", "2012-07-01 00:30", "2013-01-01"),
                ("post", "2013-06-30 23:00", "2014-01-01"),
            ):
                dates = pd.date_range(start, end, freq=HALF_HOUR)
                ids, raw = load_window(archive, member, dates)
                positions = ids.get_indexer(homes)
                if (positions < 0).any():
                    raise ValueError("Unknown household in complete panel")
                readings = raw[:, positions]
                del raw
                interpolate_short_gaps(readings)
                yield group, period, homes, dates, readings


def summarize(project):
    panel, _ = build_panel(project)
    matches, dropped = windows(project)
    high = matches["high"].to_numpy()
    results = {"N": {}, "D": {}}
    for group, period, homes, dates, readings in iter_readings(project, panel):
        rows = dates.get_indexer(matches[period])
        if (rows < 0).any():
            raise ValueError("Unknown matching slot")
        observed = readings[rows]
        if not np.isfinite(observed).all():
            raise ValueError("Missing selected readings in complete panel")
        energy = np.array([observed[high].sum(axis=0).mean(), observed[~high].sum(axis=0).mean()])
        results[group][period] = {
            "households": len(homes),
            "mean_kwh_per_household": energy.tolist(),
            "share_of_two_windows_pct": (100 * energy / energy.sum()).tolist(),
            "mean_kw_per_household": (energy / (np.array([high.sum(), (~high).sum()]) / 2)).tolist(),
        }
    return {"high_slots": int(high.sum()), "low_slots": int((~high).sum()),
            "unmatched_slots": dropped, "groups": results}


def plot(summary, output):
    groups = summary["groups"]
    group_styles = (
        ("N", "Control group", "Flat tariff", "#316685", "#b8d7e8"),
        ("D", "Experimental group", "Dynamic tariff", "#944263", "#edc5d6"),
    )
    periods = ("pre", "post")
    positions = np.array([0, 1.65])
    canvas, ink, muted = "#f4f6fa", "#202c3b", "#516173"

    def change_label(change):
        if abs(change) < .05:
            return "→  0.0 kWh"
        arrow = "↑" if change > 0 else "↓"
        sign = "+" if change > 0 else "−"
        return f"{arrow}  {sign}{abs(change):.1f} kWh"

    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0", "text.color": ink,
                                      "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink}):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 6), facecolor=canvas)
        fig.subplots_adjust(left=.085, right=.97, top=.75, bottom=.22, wspace=.15)
        for ax, (group, name, tariff, dark, light) in zip(axes, group_styles):
            rows = [groups[group][period] for period in periods]
            energy = np.array([row["mean_kwh_per_household"] for row in rows])
            shares = np.array([row["share_of_two_windows_pct"] for row in rows])
            totals = energy.sum(axis=1)
            width = .59
            ax.bar(positions, energy[:, 0], width=width, color=dark, linewidth=0)
            ax.bar(positions, energy[:, 1], bottom=energy[:, 0], width=width, color=light, linewidth=0)
            centers = np.column_stack((energy[:, 0] / 2, energy[:, 0] + energy[:, 1] / 2))

            for i, x in enumerate(positions):
                for j, (label, color) in enumerate((("High-price", "white"), ("Low-price", ink))):
                    ax.text(x, centers[i, j], f"{label}\n{energy[i, j]:.1f} kWh\n{shares[i, j]:.1f}%",
                            ha="center", va="center", color=color, fontsize=9, linespacing=1.25)
                ax.text(x, totals[i] + 4, f"{totals[i]:.1f} kWh", ha="center", va="bottom",
                        color=ink, fontsize=9, fontweight="bold")

            midpoint = positions.mean()
            for center, change in zip(centers.mean(axis=0), energy[1] - energy[0]):
                ax.text(midpoint, center, change_label(change), ha="center", va="center",
                        color=dark, fontsize=10, fontweight="bold")
            ax.text(midpoint, max(totals) + 10, change_label(totals[1] - totals[0]),
                    ha="center", va="center", color=muted, fontsize=9, fontweight="bold")

            count = rows[0]["households"]
            ax.text(0, 1.13, name, transform=ax.transAxes, ha="left",
                    fontsize=13, color=dark, fontweight="bold")
            ax.text(0, 1.055, f"{tariff} · {count:,} households", transform=ax.transAxes,
                    ha="left", fontsize=9, color=muted)
            ax.set(ylim=(0, 186), yticks=[0, 40, 80, 120, 160], xlim=(-.48, 2.13))
            ax.set_xticks(positions, ["Before trial\nJul–Dec 2012", "During trial\nJul–Dec 2013"])
            ax.tick_params(axis="both", labelsize=9)
            ax.grid(axis="x", visible=False)
            sns.despine(ax=ax, left=True, bottom=True)

        axes[0].set_ylabel("Mean kWh per household", fontsize=9)
        fig.suptitle("Electricity use before and during the tariff trial",
                     x=.085, y=.96, ha="left", fontsize=19, fontweight="bold", color=ink)
        fig.text(.085, .895, "Matched high- and low-price windows", fontsize=11, color=muted)
        fig.text(.085, .092,
                 "Arrows show the observed change from 2012 to 2013. Percentages are shares of each bar.",
                 fontsize=9, color=ink)
        fig.text(.085, .055,
                 f"Each bar covers {summary['high_slots']} high-price and {summary['low_slots']} low-price half-hours.",
                 fontsize=9, color=muted)
        fig.savefig(output, dpi=180)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.project)
    plot(result, args.plot)
    print(json.dumps(result, indent=2, allow_nan=False))

