"""Summarize observed response contrasts across SB events and CM episodes."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D

from evaluate_ukds_2013_uplift import END, START
from evaluate_ukds_event_tlearner import (
    HALF_HOUR, iter_event_outcomes, match, measure, outcomes, read_calendar,
)
from evaluate_ukds_tariff_did import SEED

PANELS = (
    ("sb_high", "signal_kwh", "SB High · high-price window", "kWh per household per event", "#a34f68"),
    ("sb_low", "signal_kwh", "SB Low · low-price window", "kWh per household per event", "#3e788a"),
    ("cm", "signal_kwh", "CM · high-price window", "kWh per household per episode", "#a34f68"),
    ("cm", "share_pp", "CM · high-price share", "Percentage points", "#7466a3"),
)


def event_contrasts(project, reference):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != reference["used_events"] or excluded != reference["excluded_events"]:
        raise ValueError("Event calendar differs from the T-learner comparison")
    energy = measure(project, dates, events)
    sample = outcomes(energy, events).dropna()
    energy = energy.loc[:, sample.index]
    treated = sample.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if counts != reference["households"]:
        raise ValueError("Household sample differs from the T-learner comparison")
    rows, responses = [], {}
    for details, changes in iter_event_outcomes(energy, events):
        responses.setdefault(details["kind"], []).append((details["day"], changes))
        contrasts = changes[:, treated].mean(axis=1) - changes[:, ~treated].mean(axis=1)
        result = dict(zip(("signal_kwh", "before_kwh", "after_kwh", "share_pp"), contrasts.tolist()))
        result["net_kwh"] = float(contrasts[:3].sum())
        result["signal_kwh_per_hour"] = result["signal_kwh"] / details["window_hours"][0]
        rows.append({**details, **result})
    df = pd.DataFrame(rows)
    for name, old in reference["observed_difference"].items():
        kind, metric = name.rsplit("_", 2)[0], "_".join(name.rsplit("_", 2)[1:])
        np.testing.assert_allclose(df.loc[df["kind"].eq(kind), metric].mean(), old, atol=1e-12)
    return df, counts, responses, treated


def summarize(frame):
    result = {}
    for kind, rows in frame.groupby("kind", sort=False):
        result[kind] = {}
        for metric in ("signal_kwh", "before_kwh", "after_kwh", "net_kwh", "signal_kwh_per_hour", "share_pp"):
            values = rows[metric].dropna()
            if values.empty:
                continue
            q1, median, q3 = values.quantile([.25, .5, .75])
            result[kind][metric] = {
                "mean": float(values.mean()), "sd": float(values.std()), "median": float(median),
                "iqr": [float(q1), float(q3)], "range": [float(values.min()), float(values.max())],
                "negative": int(values.lt(0).sum()), "positive": int(values.gt(0).sum()), "events": len(values),
            }
    return result


def plot(frame, path):
    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 5.9), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.085, right=.97, top=.78, bottom=.14, wspace=.23, hspace=.66)
        rng = np.random.default_rng(SEED)
        for ax, (kind, metric, title, unit, color) in zip(axes.flat, PANELS):
            rows = frame[frame["kind"].eq(kind)]
            values = rows[metric].to_numpy()
            ax.axvline(0, color="#677487", linestyle="--", linewidth=1.1, zorder=1)
            ax.scatter(values, .20 + rng.uniform(-.12, .12, len(values)), color=color,
                       edgecolor="white", linewidth=.45, alpha=.74, s=28, zorder=2)
            ax.boxplot(values, positions=[-.20], vert=False, widths=.22, whis=0, showfliers=False,
                       patch_artist=True, boxprops={"facecolor": color, "alpha": .35, "edgecolor": color},
                       medianprops={"color": "#273240", "linewidth": 1.7},
                       whiskerprops={"linewidth": 0}, capprops={"linewidth": 0})
            ax.scatter([values.mean()], [-.20], color="#273240", marker="D", s=28, zorder=4)
            ax.set(ylim=(-.47, .47), xlabel=unit, yticks=[])
            ax.set_title(f"{title}  ·  n = {len(values)}", loc="left", fontsize=11, color="#202c3b")
            ax.tick_params(axis="x", labelsize=9)
            ax.xaxis.label.set_size(9)
            ax.grid(axis="y", visible=False)
            sns.despine(ax=ax, left=True, bottom=True)
        fig.suptitle("Price-signal response varies across events", x=.085, y=.96, ha="left",
                     fontsize=17, fontweight="bold", color="#202c3b")
        fig.legend(handles=[
            Line2D([], [], color="#7466a3", marker="o", linestyle="None", label="One event or episode"),
            Line2D([], [], color="#7466a3", linewidth=7, alpha=.35, label="Middle 50%"),
            Line2D([], [], color="#273240", marker="D", linestyle="None", label="Mean"),
        ], loc="upper left", bbox_to_anchor=(.08, .90), ncols=3, frameon=False, fontsize=9)
        fig.text(.085, .045, "Dynamic tariff minus control, after subtracting consumption on matched no-signal days.",
                 fontsize=9, color="#536172")
        fig.savefig(path, dpi=175)
        plt.close(fig)


def plot_households(responses, treated, path):
    titles = ("SB High · high-price window", "SB Low · low-price window",
              "CM · high-price window", "CM · high-price share")
    group_styles = (("Control group", ~treated, "#31647e"), ("Experimental group", treated, "#9a4769"))
    rng = np.random.default_rng(SEED)

    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        fig, axes = plt.subplots(4, 2, sharey="row", figsize=(12.5, 11), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.085, right=.97, top=.86, bottom=.08, wspace=.15, hspace=.60)
        for column, (group, mask, color) in enumerate(group_styles):
            bounds = axes[0, column].get_position()
            fig.text((bounds.x0 + bounds.x1) / 2, .916, f"{group} · {mask.sum():,} households",
                     ha="center", color=color, fontsize=11, fontweight="bold")
        for r, ((kind, metric, _, _, _), title) in enumerate(zip(PANELS, titles)):
            entries = sorted(responses[kind], key=lambda item: item[0])
            metric_index = 3 if metric == "share_pp" else 0
            values = np.stack([changes[metric_index] for _, changes in entries])
            assert np.isfinite(values).all()
            n_events = len(entries)
            x = np.arange(n_events)
            tick_step = 2 if n_events < 20 else 6
            ticks = np.unique(np.r_[x[::tick_step], x[-1]])
            for ax, (_, mask, color) in zip(axes[r], group_styles):
                group_values = values[:, mask]
                dot_x = x[:, None] + rng.uniform(-.28, .28, group_values.shape)
                ax.set_yscale("asinh", linear_width=2 if metric == "share_pp" else .4)
                ax.axhline(0, color="#7b8691", linewidth=1.1, linestyle="--", zorder=1)
                ax.scatter(dot_x, group_values, s=4, color=color, alpha=.012, linewidths=0, zorder=2)
                ax.scatter(x, np.median(group_values, axis=1), color="#273240", marker="D", s=12,
                           edgecolor="white", linewidth=.3, zorder=3)
                ax.set_xlim(-.6, n_events - .4)
                ax.set_xticks(ticks, ticks + 1)
                ax.tick_params(axis="both", labelsize=8, length=0)
                ax.set_title(f"{title} · {n_events} " + ("episodes" if kind == "cm" else "events"),
                             fontsize=10, loc="left", color="#273240")
                ax.grid(axis="x", visible=False)
                sns.despine(ax=ax, left=True, bottom=True)
            left_ax = axes[r, 0]
            lo, hi = left_ax.get_ylim()
            marks = [-100, -50, -10, 0, 10, 50, 100] if metric == "share_pp" else [-100, -30, -10, -2, 0, 2, 10, 30, 100]
            marks = [value for value in marks if lo <= value <= hi]
            left_ax.set_yticks(marks, [str(value).replace("-", "−") for value in marks])
            left_ax.minorticks_off()
            left_ax.set_ylabel("Change (p.p.)" if metric == "share_pp" else "Change (kWh)", fontsize=9)

        fig.suptitle("Household responses by price event", x=.085, y=.975, ha="left",
                     fontsize=19, fontweight="bold", color="#202c3b")
        fig.supxlabel("Event or episode number (chronological within type)", y=.044, fontsize=9)
        fig.text(.085, .019,
                 "One dot per household per event. Diamonds mark medians. Vertical axes compress extremes.",
                 fontsize=9, color="#536172")
        fig.savefig(path, dpi=185)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, required=True)
    parser.add_argument("--households-plot", type=Path)
    args = parser.parse_args()
    prior = json.loads((args.project / "output/eda/event-tlearner.json").read_text())
    frame, counts, responses, treated = event_contrasts(args.project, prior)
    plot(frame, args.plot)
    if args.households_plot:
        plot_households(responses, treated, args.households_plot)
    print(json.dumps({"households": counts, "summary": summarize(frame),
                      "events": frame.astype(object).where(frame.notna(), None).to_dict("records")},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
