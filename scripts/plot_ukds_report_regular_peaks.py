"""Draw the report's paired charts using NESO curves and saved household shares."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from evaluate_ukds_system_peaks import DAY_TYPES, choose_windows, profiles


INK = "#263345"
MUTED = "#536072"
CARD = "#f4f6fa"
LEGEND = "#e7ebf1"
GRID = "#e8ecf1"
YEAR_COLORS = ("#315d78", "#96506e")
GROUP_COLORS = (("#4c687b", "#dce6ec", "#a4b9c7"),
                ("#805469", "#efe1e7", "#c5a5b4"))
PEAK_ZONE = "#e9ddd0"


def draw(project, output):
    years = [profiles(project / f"data/raw/neso/{year}.csv") for year in (2012, 2013)]
    windows = choose_windows(years[0])
    summary = json.loads((project / "output/eda/three-periods.json").read_text())
    groups = summary["results"]["all_days"]["groups"]

    with plt.rc_context({"font.family": "DejaVu Sans", "svg.fonttype": "none",
                         "text.color": INK, "axes.labelcolor": INK}):
        fig = plt.figure(figsize=(14, 4.65), facecolor="white")
        cards = fig.add_gridspec(1, 2, left=.012, right=.988, bottom=.035, top=.965, wspace=.04)
        panels = [fig.add_subplot(card) for card in cards]
        for panel, title in zip(panels, ("Daily grid demand in England and Wales",
                                         "Household electricity use by demand period")):
            panel.set_facecolor(CARD)
            panel.set(xticks=[], yticks=[])
            panel.spines[:].set_visible(False)
            panel.text(.5, .94, title, ha="center", va="center", fontsize=14, fontweight="bold")
            panel.add_patch(plt.Rectangle((.055, .05), .89, .125, color=LEGEND, lw=0))

        time = (np.arange(48) + .5) / 2
        for index, (kind, title) in enumerate(zip(DAY_TYPES,
                                                         ("Weekdays", "Weekends", "Bank holidays"))):
            bounds = panels[0].get_position()
            ax = fig.add_axes([bounds.x0 + bounds.width * (.095 + .30 * index),
                               .29, bounds.width * .255, .47])
            for start, end in windows["weekday" if kind == "weekday" else "weekend_holiday"]:
                ax.axvspan(start / 2, end / 2, color=PEAK_ZONE, linewidth=0)
            for profile, color, line in zip(years, YEAR_COLORS, ("-", "--")):
                ax.plot(time, profile.loc[kind] / 1000, color=color, linestyle=line, lw=1.8)
            ax.set(xlim=(0, 24), ylim=(18, 49), xticks=[0, 6, 12, 18, 24], yticks=[20, 30, 40])
            ax.set_xticklabels(["00", "06", "12", "18", "24"])
            ax.tick_params(length=0, labelsize=8, labelleft=index == 0, colors=MUTED)
            if index == 0:
                ax.set_ylabel("Mean demand (GW)", fontsize=9)
            ax.set_title(title, fontsize=11, pad=9)
            ax.grid(axis="y", color=GRID, lw=.7)
            ax.spines[:].set_visible(False)

        for index, (period, year) in enumerate(zip(("pre", "post"), (2012, 2013))):
            bounds = panels[1].get_position()
            ax = fig.add_axes([bounds.x0 + bounds.width * (.095 + .45 * index),
                               .29, bounds.width * .39, .47])
            shares = np.array([groups[group][period]["share_of_daily_kwh_pct"] for group in ("N", "D")])
            bottoms = np.zeros(2)
            for i, values in enumerate(shares.T):
                bars = ax.bar([0, 1], values, bottom=bottoms, width=.57,
                              color=[palette[i] for palette in GROUP_COLORS],
                              edgecolor="white", lw=.65, zorder=3)
                ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], label_type="center",
                             color="white" if i == 0 else INK, fontsize=9, fontweight="bold")
                bottoms += values
            ax.set(xlim=(-.54, 1.54), ylim=(0, 100), xticks=[0, 1], yticks=[0, 25, 50, 75, 100])
            ax.set_xticklabels(["Control", "Dynamic"])
            ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
            ax.tick_params(length=0, labelsize=8, labelleft=index == 0, colors=MUTED)
            ax.set_title(f"Jul–Dec {year}", fontsize=11, pad=9)
            ax.grid(axis="y", color=GRID, lw=.7)
            ax.spines[:].set_visible(False)

        panels[0].text(.5, .214, "London local time · July–December", ha="center", color=MUTED, fontsize=9)
        panels[1].text(.5, .214, "Share of all daily use · Evening peak 16:30–19:30",
                       ha="center", color=MUTED, fontsize=9)
        line_keys = [Line2D([], [], color=color, ls=line, lw=2) for color, line in zip(YEAR_COLORS, ("-", "--"))]
        panels[0].legend([*line_keys, Patch(facecolor=PEAK_ZONE)], ["2012", "2013", "Fixed peak windows"],
                         loc="center", bbox_to_anchor=(.5, .112), ncol=3, frameon=False, fontsize=9)
        panels[1].legend([tuple(Patch(facecolor=p[i]) for p in GROUP_COLORS) for i in (0, 1, 2)],
                         ["Evening peak", "Base", "Low demand"], loc="center",
                         bbox_to_anchor=(.5, .112), ncol=3, frameon=False, fontsize=9,
                         handler_map={tuple: HandlerTuple(ndivide=None, pad=.15)})
        fig.savefig(output.with_suffix(".png"), dpi=200)
        fig.savefig(output.with_suffix(".svg"))
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    draw(args.project, args.output)
