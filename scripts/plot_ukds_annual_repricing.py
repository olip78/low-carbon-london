"""Reprice complete 2013 household profiles at flat and dynamic rates."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from build_ukds_daily_features import HALF_HOUR, interpolate_short_gaps, load_window
from evaluate_ukds_tariff_did import FLAT_RATE, SEED

START = pd.Timestamp("2013-01-01")
MID = pd.Timestamp("2013-07-01")
END = pd.Timestamp("2014-01-01")
PAD = 3 * HALF_HOUR
LABELS = {"N": "Comparison group", "D": "Dynamic group"}
PALETTE = {"Comparison group": "#4c758e", "Dynamic group": "#97566f"}


def reprice(project):
    raw = pd.read_csv(project / "data/processed/ukds-7857/tariff_intervals.csv", parse_dates=["gmt_end"])
    tariff = raw.set_index("gmt_end")["Price"]
    frames = []
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group, label in LABELS.items():
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group.lower()}.csv")]
            halves = []
            for start, end in ((START, MID), (MID, END)):
                dates = pd.date_range(max(START, start - PAD) + HALF_HOUR, min(END, end + PAD), freq=HALF_HOUR)
                ids, readings = load_window(archive, member, dates)
                interpolate_short_gaps(readings)
                window = (dates > start) & (dates <= end)
                usage = readings[window]
                rate = tariff.reindex(dates[window]).to_numpy()
                if not np.isfinite(rate).all():
                    raise ValueError("Missing or invalid tariff slots")
                halves.append(pd.DataFrame({"kwh": usage.sum(axis=0), "dynamic_gbp": rate @ usage},
                                           index=ids))
                del usage, readings
            combined = halves[0].add(halves[1]).dropna()
            combined = combined.loc[combined["kwh"] > 0].copy()
            combined["flat_gbp"] = FLAT_RATE * combined["kwh"]
            combined["saving_gbp"] = combined["flat_gbp"] - combined["dynamic_gbp"]
            combined["saving_p_kwh"] = 100 * combined["saving_gbp"] / combined["kwh"]
            frames.append(combined.assign(group=group, label=label))
    annual = pd.concat(frames, verify_integrity=True)
    full_months = pd.read_parquet(project / "data/processed/ukds-7857/household_month.parquet")
    totals = full_months.groupby(level=0).agg(
        kwh=("kwh_available", "sum"), missing=("missing_slots", "sum"), months=("month", "size")
    )
    eligible = totals[(totals["missing"].eq(0)) & (totals["months"].eq(12)) & totals["kwh"].gt(0)]
    if not annual.index.sort_values().equals(eligible.index.sort_values()):
        raise ValueError("Annual household sample differs from processed meter totals")
    np.testing.assert_allclose(annual["kwh"], eligible.loc[annual.index, "kwh"], rtol=1e-10)
    return annual


def plot(frame, path):
    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        fig, ax = plt.subplots(figsize=(8, 4.65), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.14, right=.97, top=.80, bottom=.22)
        order = list(LABELS.values())
        rng = np.random.default_rng(SEED)
        for pos, label in enumerate(order):
            data = frame.loc[frame["label"].eq(label), "saving_p_kwh"]
            ax.scatter(pos + rng.uniform(-.22, .22, len(data)), data, color=PALETTE[label],
                       alpha=.12, s=8, linewidth=0, zorder=2)
        sns.boxplot(data=frame, x="label", y="saving_p_kwh", hue="label", order=order, hue_order=order,
                    palette=PALETTE, dodge=False, saturation=.75, width=.23, whis=(5, 95),
                    showfliers=False, linewidth=1.1, legend=False, ax=ax, zorder=3,
                    showmeans=True, meanprops={"marker": "D", "markerfacecolor": "#273240",
                                               "markeredgecolor": "white", "markersize": 5})
        ax.axhline(0, color="#677487", linestyle="--", linewidth=1)
        ax.set_xticks(range(len(order)), [
            f"{label}\n{frame['label'].eq(label).sum():,} households" for label in order
        ])
        ax.set(xlabel="", ylabel="Flat cost minus dynamic cost (p/kWh)")
        ax.tick_params(labelsize=9, length=0)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax, left=True, bottom=True)
        fig.suptitle("Electricity cost for the same usage under both tariffs",
                     x=.14, y=.96, ha="left", fontsize=15, fontweight="bold", color="#202c3b")
        fig.text(.14, .885, "January–December 2013", fontsize=10, color="#536172")
        fig.text(.14, .047, "One dot per household · Diamonds show means · Whiskers show the 5th and 95th percentiles",
                 fontsize=8, color="#536172")
        fig.savefig(path, dpi=185)
        plt.close(fig)


def plot_group_repricing(frame, group, path):
    saving = frame.loc[frame["group"].eq(group), "saving_p_kwh"]
    if group == "D":
        saving = -saving
    width = .08
    extent = int(np.ceil(frame["saving_p_kwh"].abs().max() / width))
    edges = np.arange(-extent, extent + 1) * width
    peaks = [100 * np.histogram(rows["saving_p_kwh"], edges)[0].max() / len(rows)
             for _, rows in frame.groupby("group")]
    data = pd.DataFrame({"saving": saving, "comparison": np.where(
        saving >= 0, "Saves money", "Costs more"
    )})
    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        fig, ax = plt.subplots(figsize=(8, 4.65), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.12, right=.97, top=.76, bottom=.22)
        sns.histplot(data=data, x="saving", hue="comparison", bins=edges, stat="percent", multiple="stack", alpha=.85,
                     hue_order=["Costs more", "Saves money"],
                     palette={"Costs more": "#a65c68", "Saves money": "#4c758e"},
                     linewidth=.45, edgecolor="white", legend=False, ax=ax)
        ax.axvline(0, color="#536172", linestyle="--", linewidth=1.2)
        ax.set(xlabel="Savings from switching tariffs (p/kWh)", ylabel="Share of households (%)",
               xlim=(edges[0] - width, edges[-1] + width), ylim=(0, max(peaks) * 1.08))
        ax.tick_params(labelsize=9, length=0)
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax, left=True, bottom=True)
        if group == "N":
            title = "What would the comparison group have paid on the dynamic tariff?"
            note = f"{saving.gt(0).mean():.1%} would pay less at the dynamic rates (bars to the right of zero)."
        else:
            title = "What would the dynamic group have paid on the flat tariff?"
            note = f"{saving.lt(0).mean():.1%} would pay more at the flat rate (red bars to the left of zero)."
        fig.suptitle(title, x=.12, y=.96, ha="left", fontsize=14, fontweight="bold", color="#202c3b")
        fig.text(.12, .89, f"Same electricity use under both tariffs · {len(saving):,} households · Full year 2013",
                 fontsize=9, color="#536172")
        fig.text(.12, .06, note, fontsize=9, color="#202c3b")
        fig.savefig(path, dpi=185)
        plt.close(fig)


def summarize(frame):
    return {
        label: {"households": int(len(group)),
                "dynamic_cheaper_share": float(group["saving_gbp"].gt(0).mean()),
                "mean_saving_p_kwh": float(group["saving_p_kwh"].mean()),
                "mean_saving_gbp": float(group["saving_gbp"].mean()),
                "median_saving_gbp": float(group["saving_gbp"].median())}
        for label, group in frame.groupby("group")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--comparison-plot", type=Path)
    parser.add_argument("--dynamic-plot", type=Path)
    args = parser.parse_args()
    annual = reprice(args.project)
    plot(annual, args.plot)
    if args.comparison_plot:
        plot_group_repricing(annual, "N", args.comparison_plot)
    if args.dynamic_plot:
        plot_group_repricing(annual, "D", args.dynamic_plot)
    print(json.dumps(summarize(annual), indent=2, allow_nan=False))
