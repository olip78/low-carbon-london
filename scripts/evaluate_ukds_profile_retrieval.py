"""Evaluate consistency of UKDS household features across disjoint sets of 2012 days."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_ukds_daily_features import END, START, iter_household_profiles, summarize_household


DAY_TYPES = ("weekday", "weekend_holiday")
MIN_SHAPE_DAYS = (30, 12)
MIN_PEAK_DAYS = 2


def build_experiment_frames(project, summarize=summarize_household):
    rows = {name: [] for name in ("h1", "h2", "h2_even_weeks", "h2_odd_weeks")}
    for label, start, end in (("h1", "2012-01-01", START), ("h2", START, END), ("weeks", START, END)):
        week_split = label == "weeks"
        for ids, days, weekend, profiles in iter_household_profiles(
            project, start, end, interpolate_within_weeks=week_split
        ):
            if week_split:
                even = days.isocalendar().week.to_numpy() % 2 == 0
                masks = {"h2_even_weeks": even, "h2_odd_weeks": ~even}
            else:
                masks = {label: np.ones(len(days), dtype=bool)}
            for name, mask in masks.items():
                rows[name].extend(
                    summarize(household, profile[mask], weekend[mask], low_kwh=0.1)
                    for household, profile in zip(ids, profiles)
                )
    return {name: pd.DataFrame(items).set_index("Household_id").sort_index()
            for name, items in rows.items()}


def eligible(frame):
    selected = pd.Series(True, index=frame.index)
    for day_type, n_days in zip(DAY_TYPES, MIN_SHAPE_DAYS):
        selected &= frame[f"profile_{day_type}_shape_days"].ge(n_days)
        selected &= frame[f"profile_{day_type}_peak_days"].ge(MIN_PEAK_DAYS)
    return frame.index[selected]


def select_variants(frame):
    columns = frame.columns
    volume = [name for name in columns if name.endswith(("_daily_mean_kwh", "_daily_sd_kwh"))]
    means = [name for name in columns if name.endswith("_mean_share")]
    variation = [name for name in columns if name.endswith(("_sd_share", "_sd_minutes"))
                 and "period_sd_share" not in name]
    extras = [name for name in columns if name.endswith(("_period_sd_share", "_day_fraction"))]
    return {
        "volume": volume,
        "shape_means": means,
        "shape_variation": variation,
        "shape": means + variation,
        "volume_and_shape": volume + means + variation,
        "all_behavior": volume + means + variation + extras,
    }


def retrieval_metrics(reference, query):
    """Rank the matching reference household for each query in Euclidean distance."""
    # The reference determines the scale and the set of nonconstant features.
    reference = reference.to_numpy(dtype=float)
    query = query.to_numpy(dtype=float)
    if not (np.isfinite(reference).all() and np.isfinite(query).all()):
        raise ValueError("Selected households have missing behavior features")
    scales = reference.std(axis=0)
    active = scales > 1e-12
    means = reference[:, active].mean(axis=0)
    reference = (reference[:, active] - means) / scales[active]
    query = (query[:, active] - means) / scales[active]
    norms = (reference ** 2).sum(axis=1)
    n = len(reference)
    closer, tied = np.empty(n, dtype=int), np.empty(n, dtype=int)

    for start in range(0, n, 256):
        positions = np.arange(start, min(start + 256, n))
        current = query[positions]
        # The query norm adds a constant to all distances for that query.
        differences = norms - 2 * current @ reference.T
        own = differences[np.arange(len(positions)), positions, None]
        offsets = differences - own
        closer[positions] = (offsets < -1e-10).sum(axis=1)
        tied[positions] = (np.abs(offsets) <= 1e-10).sum(axis=1)

    return {
        "active_features": int(active.sum()),
        **{f"top_{k}": float(np.clip((k - closer) / tied, 0, 1).mean()) for k in (1, 5, 10)},
        "median_rank": float(np.median(closer + (tied + 1) / 2)),
    }


def evaluate(frames, variants=None):
    if variants is None:
        variants = select_variants(frames["h1"])
    eligible_ids = {name: eligible(frame) for name, frame in frames.items()}
    common = eligible_ids["h1"].intersection(eligible_ids["h2"])
    same_season = common.intersection(eligible_ids["h2_even_weeks"]).intersection(eligible_ids["h2_odd_weeks"])
    results = {}
    for label, ref, query, ids in (
        ("halves", "h1", "h2", common),
        ("halves_on_common_cohort", "h1", "h2", same_season),
        ("alternating_weeks", "h2_even_weeks", "h2_odd_weeks", same_season),
    ):
        if len(ids) < 10:
            raise ValueError(f"Too few eligible households for {label}")
        results[label] = {
            "households": len(ids),
            "dynamic_tariff_group": int(ids.str.startswith("D").sum()),
            "metrics": {
                name: retrieval_metrics(frames[ref].loc[ids, cols], frames[query].loc[ids, cols])
                for name, cols in variants.items()
            },
        }
    return {
        "min_weekday_shape_days": MIN_SHAPE_DAYS[0],
        "min_weekend_holiday_shape_days": MIN_SHAPE_DAYS[1],
        "min_peak_days_per_day_type": MIN_PEAK_DAYS,
        "features": variants,
        "eligible_by_window": {name: len(ids) for name, ids in eligible_ids.items()},
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(build_experiment_frames(args.project)), indent=2))

