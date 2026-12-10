"""Evaluate pseudo-signals on 2013 days with the ordinary tariff in both groups."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_event_ate import POOLED, nuisance_predictions, summarize
from evaluate_ukds_event_tlearner import (
    END, HALF_HOUR, SEED, START, feature_sets, iter_event_outcomes, match, measure, read_calendar,
)
from evaluate_ukds_load_did import london_start
from evaluate_ukds_sb_duration_tlearner import TAGS
from plot_ukds_tariff_signals import BASE

CALENDAR_DRAWS = 1000
WEEKS = 8
KEYS = (*POOLED, *TAGS)


def split_windows(stamps, windows):
    cuts = np.cumsum([len(window) for window in windows])[:-1]
    return np.split(np.asarray(stamps, dtype="datetime64[ns]"), cuts)


def placebo_candidates(schedule, dates, event):
    details, windows, _ = event
    anchor = pd.Timestamp(details["day"])
    local = london_start(np.concatenate(windows))
    offsets = []
    for step in range(-WEEKS, WEEKS + 1):
        if not step:
            continue
        stamps = local + pd.Timedelta(weeks=step)
        rows = schedule.reindex(stamps)
        if rows["ordinary"].eq(True).all() and rows["gmt_end"].isin(dates).all():
            offsets.append((step, rows["gmt_end"].to_numpy()))
    candidates = []
    for position, (step, stamps) in enumerate(offsets):
        before = offsets[:position][::-1]
        after = offsets[position + 1:]
        before = [row for row in before if step - row[0] <= WEEKS]
        after = [row for row in after if row[0] - step <= WEEKS]
        refs = [before[0], after[0]] if before and after else (before + after)[:2]
        if not refs:
            continue
        labels = {**details, "day": str((anchor + pd.Timedelta(weeks=step)).date()),
                  "reference_days": [str((anchor + pd.Timedelta(weeks=n)).date()) for n, _ in refs]}
        candidates.append((labels, split_windows(stamps, windows),
                           [split_windows(stamp, windows) for _, stamp in refs]))
    return candidates


def candidates(schedule, dates, events):
    event_days = set(schedule.loc[schedule["Price"].ne(BASE), "day"])
    no_next_signal = ~(schedule["day"] + pd.Timedelta(days=1)).isin(event_days)
    ordinary = schedule["Price"].eq(BASE) & ~schedule["day"].isin(event_days) & no_next_signal
    local_unique = ~schedule["local"].duplicated(keep=False)
    marked = schedule.loc[local_unique].assign(ordinary=ordinary).set_index("local").sort_index()
    return [placebo_candidates(marked, dates, event) for event in events]


def label_indices(meta):
    if meta["kind"] == "cm":
        return {"cm_signal_kwh": 0, "cm_share_pp": 3}
    return {f"{meta['kind']}_signal_kwh": 0, meta["tag"]: 0}


def means(items):
    values = {key: [] for key in KEYS}
    for meta, response in items:
        for key, index in label_indices(meta).items():
            values[key].append(response[index])
    return np.column_stack([np.mean(values[key], axis=0) for key in KEYS])


def calendar_benchmark(true, pools, treated):
    contrasts = {}
    for pool in pools:
        for meta, delta in pool:
            contrasts[id(delta)] = (meta, delta[:, treated].mean(axis=1) - delta[:, ~treated].mean(axis=1))
    rng = np.random.default_rng(SEED)
    values = np.empty((CALENDAR_DRAWS, len(KEYS)))
    for i in range(CALENDAR_DRAWS):
        drawn = [pool[rng.integers(len(pool))] for pool in pools]
        values[i] = means(contrasts[id(delta)] for _, delta in drawn)
    actual = true[treated].mean(axis=0) - true[~treated].mean(axis=0)
    return {
        label: {
            "real_raw": float(actual[j]),
            "pseudo_median": float(np.median(values[:, j])),
            "pseudo_95_range": np.quantile(values[:, j], [.025, .975]).tolist(),
            "calendars_at_least_as_extreme": int((abs(values[:, j]) >= abs(actual[j])).sum()),
            "draws": values[:, j].tolist(),
        }
        for j, label in enumerate(KEYS)
    }


def event_levels(aggregates, events):
    offset = 0
    for meta, _, references in events:
        use = aggregates.iloc[offset:offset + 3].to_numpy()
        offset += 3 * (1 + len(references))
        if meta["kind"] == "cm":
            total = use.sum(axis=0)
            share = np.divide(100 * use[0], total, out=np.full(total.shape, np.nan), where=total > 0)
            use = np.vstack((use, share))
        yield meta, use
    if offset != len(aggregates):
        raise ValueError("Unexpected number of meter windows")


def run(project, previous, event_only=False):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    schedule = read_calendar(project)
    real, excluded = match(schedule, dates)
    if [meta for meta, _, _ in real] != previous["used_events"] or excluded != previous["excluded_events"]:
        raise ValueError("Unexpected change to the original event calendar")
    available = candidates(schedule, dates, real)
    pseudo = [event for pool in available for event in pool]
    placebo_meter = [(meta, windows, []) for meta, windows, _ in pseudo] if event_only else pseudo
    meter_events = [*real, *placebo_meter]
    aggregates = measure(project, dates, meter_events)
    real_end = sum(3 * (1 + len(references)) for _, _, references in real)
    real_meter = aggregates.iloc[:real_end]
    old_rows = list(iter_event_outcomes(real_meter, real))
    # Keep the original trial eligibility rule for a like-for-like calendar check.
    valid_households = np.isfinite(means(old_rows)).all(axis=1)
    if event_only:
        real_rows = list(event_levels(real_meter, real))
        candidate_rows = list(event_levels(aggregates.iloc[real_end:], placebo_meter))
        valid_households &= np.isfinite(means(real_rows)).all(axis=1)
    else:
        real_rows = old_rows
        candidate_rows = list(iter_event_outcomes(aggregates.iloc[real_end:], pseudo))
    original_count = int(valid_households.sum())
    if original_count != sum(previous["households"].values()):
        raise ValueError("Unexpected change to original household sample")
    for details, response in candidate_rows:
        if details["kind"] == "cm":
            valid_households &= np.isfinite(response[3])
    ids = aggregates.columns[valid_households].sort_values()
    positions = aggregates.columns.get_indexer(ids)

    def subset(row):
        return row[0], row[1][:, positions]

    actual, matching = [], []
    offset = 0
    excluded_placebo = []
    for original, pool in zip(real_rows, available):
        size = len(pool)
        if size:
            actual.append(subset(original))
            matching.append([subset(row) for row in candidate_rows[offset:offset + size]])
        else:
            excluded_placebo.append(original[0])
        offset += size

    chosen_rng = np.random.default_rng(SEED)
    chosen = [pool[chosen_rng.integers(len(pool))] for pool in matching]
    true, placebo = means(actual), means(chosen)
    frame, features = feature_sets(project / "data/processed/ukds-7857", pd.DataFrame(index=ids))
    treated = frame.index.str.startswith("D")
    combined = np.column_stack((true, placebo))
    m0, m1, e = nuisance_predictions(frame[features["history"]], combined, treated)
    estimates = summarize(combined, treated, m0, m1, e)
    benchmark = calendar_benchmark(true, matching, treated)
    for i, label in enumerate(KEYS):
        np.testing.assert_allclose(benchmark[label]["real_raw"], estimates[i]["raw_difference"], atol=1e-12)

    return {
        "households": {"dynamic": int(treated.sum()), "control": int((~treated).sum())},
        "original_households": original_count,
        "event_only": event_only,
        "max_shift_weeks": WEEKS, "calendar_draws": CALENDAR_DRAWS, "seed": SEED,
        "templates": [{"original": item[0], "placebo": proposed[0], "number_of_placebo_anchors": len(pool)}
                      for item, proposed, pool in zip(actual, chosen, matching)],
        "excluded_templates": excluded_placebo,
        "estimates": {label: {"actual": estimates[i], "placebo": estimates[len(KEYS) + i],
                               "calendar_benchmark_raw": benchmark[label]}
                      for i, label in enumerate(KEYS)},
    }


def plot(summary, file):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D

    titles = ("SB High · high-price window", "SB Low · low-price window",
              "CM · high-price window", "CM · high-price share")
    with sns.axes_style("whitegrid", {"grid.color": "#e6eaf0"}):
        fig, axes = plt.subplots(2, 2, figsize=(10, 5.8), facecolor="#f4f6fa")
        fig.subplots_adjust(left=.085, right=.97, top=.78, bottom=.14, wspace=.23, hspace=.62)
        for ax, label, title in zip(axes.flat, POOLED, titles):
            info = summary["estimates"][label]["calendar_benchmark_raw"]
            ax.hist(info["draws"], bins=26, color="#7b9bad", edgecolor="white", linewidth=.45)
            ax.axvline(0, color="#6e7885", linestyle="--", linewidth=1)
            ax.axvline(info["real_raw"], color="#9b4564", linewidth=2)
            ax.set_title(title, fontsize=11, loc="left")
            ax.set_xlabel("Percentage points" if label.endswith("_pp") else "kWh per household per event",
                          fontsize=9)
            ax.tick_params(labelsize=8, length=0)
            ax.grid(axis="x", visible=False)
            sns.despine(ax=ax, left=True, bottom=True)
        for ax in axes[:, 0]:
            ax.set_ylabel("Placebo calendars", fontsize=9)
        title = "Observed tariff gaps on signal and quiet days" if summary.get("event_only") else "Do price responses appear on no-signal days?"
        fig.suptitle(title, x=.085, y=.96, ha="left",
                     fontsize=17, fontweight="bold", color="#202c3b")
        fig.legend(handles=[
            Line2D([], [], linewidth=7, color="#7b9bad", label="Placebo calendars"),
            Line2D([], [], linewidth=2, color="#9b4564", label="Observed signal calendar"),
        ], loc="upper left", bbox_to_anchor=(.08, .902), ncols=2, frameon=False, fontsize=9)
        fig.text(.085, .042, "Unadjusted group contrasts on the same household sample and matching event templates.",
                 fontsize=9, color="#536172")
        fig.savefig(file, dpi=185)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path)
    parser.add_argument("--event-only", action="store_true", help="Use observed consumption in each scheduled window")
    args = parser.parse_args()
    prior = json.loads((args.project / "output/eda/event-tlearner.json").read_text())
    result = run(args.project, prior, event_only=args.event_only)
    if args.plot:
        plot(result, args.plot)
    print(json.dumps(result, indent=2, allow_nan=False))
