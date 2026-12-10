"""Plot same-profile savings under the two Low Carbon London tariffs."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from build_ukds_daily_features import HALF_HOUR, interpolate_short_gaps, load_window
from evaluate_ukds_tariff_did import FLAT_RATE, HALFYEAR_DAYS, build_panel


def reprice(project):
    panel, _ = build_panel(project)
    prices = pd.read_csv(project / "data/processed/ukds-7857/tariff_intervals.csv", parse_dates=["gmt_end"])
    end_times = pd.date_range("2013-07-01 00:30", "2014-01-01", freq=HALF_HOUR)
    tariff = prices.set_index("gmt_end")["Price"]
    if not tariff.index.is_unique:
        raise ValueError("Duplicate tariff intervals")
    rates = tariff.reindex(end_times).to_numpy()
    if not np.isfinite(rates).all():
        raise ValueError("Missing tariff intervals")
    # Include the preceding slots so short gaps across the window boundary can be reconstructed.
    padded = pd.date_range(end_times[0] - 3 * HALF_HOUR, end_times[-1], freq=HALF_HOUR)
    results = {}
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group in ("D", "N"):
            homes = panel.loc[panel["group"].eq(group)]
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group.lower()}.csv")]
            ids, readings = load_window(archive, member, padded)
            positions = ids.get_indexer(homes.index)
            if (positions < 0).any():
                raise ValueError("Missing household IDs in the consumption source")
            readings = readings[:, positions]
            interpolate_short_gaps(readings)
            usage = readings[-len(end_times):]
            total = usage.sum(axis=0)
            flat = FLAT_RATE * total
            dynamic = rates @ usage
            np.testing.assert_allclose((dynamic if group == "D" else flat) / HALFYEAR_DAYS,
                                       homes["post"], atol=1e-8, rtol=0)
            keep = total > 0
            points = 100 * (flat[keep] - dynamic[keep]) / total[keep]
            results[group] = {
                "points": points,
                "households": int(len(points)),
                "excluded_zero_consumption": int((~keep).sum()),
                "mean_p_kwh": float(points.mean()),
                "variance_p_kwh_squared": float(points.var(ddof=1)),
                "sd_p_kwh": float(points.std(ddof=1)),
                "quantiles_p_kwh": dict(zip(("p05", "p25", "p50", "p75", "p95"),
                                            np.quantile(points, [.05, .25, .50, .75, .95]).tolist())),
                "share_positive": float((points > 0).mean()),
                "mean_saving_gbp_halfyear": float((flat - dynamic).mean()),
            }
    return results


def plot(results, output):
    colors = ("#126979", "#9d502a")
    fig, ax = plt.subplots(figsize=(8, 5.15), layout="constrained")
    rng = np.random.default_rng(42)
    for position, ((_, row), color) in enumerate(zip(results.items(), colors), start=1):
        data = row["points"]
        ax.scatter(position + rng.uniform(-0.25, 0.25, len(data)), data, color=color,
                   s=9, alpha=.19, linewidths=0, zorder=2)
        ax.boxplot(data, positions=[position], widths=.22, whis=(5, 95), showfliers=False,
                   showmeans=True, patch_artist=True, zorder=3,
                   boxprops={"facecolor":(1, 1, 1, .77), "edgecolor":color},
                   medianprops={"color":color, "linewidth":1.5},
                   whiskerprops={"color":color}, capprops={"color":color},
                   meanprops={"marker":"D", "markerfacecolor":color, "markeredgecolor":"white", "markersize":7})
    ax.axhline(0, color="#5e6668", linestyle="--", linewidth=1)
    ax.set_xticks([1, 2], [f"Dynamic tariff · {results['D']['households']} households",
                            f"Flat tariff · {results['N']['households']} households"])
    ax.set_ylabel("Flat cost minus dynamic cost (p/kWh)")
    ax.set_title("Same-profile cost under two tariffs", loc="left", fontweight="bold", pad=15)
    ax.grid(axis="y", alpha=.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("Jul–Dec 2013 · dot: household · diamond: mean · whiskers: 5th and 95th percentiles", fontsize=9)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, required=True)
    args = parser.parse_args()
    result = reprice(args.project)
    plot(result, args.plot)
    print(json.dumps({group:{k:v for k,v in entry.items() if k != "points"} for group,entry in result.items()},
                     indent=2, allow_nan=False))

