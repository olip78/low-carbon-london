"""Evaluate weekly flexibility features against the five-period baseline."""
import argparse
import json
from pathlib import Path

import pandas as pd

from build_ukds_daily_features import END, START, iter_household_profiles, summarize_household
from build_ukds_weekly_flexibility import summarize
from evaluate_ukds_hourly_profiles import cost_comparison, group_comparison
from evaluate_ukds_profile_retrieval import eligible, retrieval_metrics, select_variants


def historical_frames(project):
    old_rows, flex_frames = [], []
    for ids, days, weekend, readings in iter_household_profiles(project, "2012-01-01", START):
        old_rows.extend(summarize_household(key, row, weekend, 0.1) for key, row in zip(ids, readings))
        flex_frames.append(summarize(ids, days, weekend, readings))
    old = pd.DataFrame(old_rows).set_index("Household_id").sort_index()
    return old, pd.concat(flex_frames, verify_integrity=True).sort_index()


def retrieval(project, old_h2, flex_h2, variants):
    old_h1, flex_h1 = historical_frames(project)
    usable = [
        f.index[f.notna().all(axis=1)]
        for f in (flex_h1, flex_h2)
    ]
    ids = eligible(old_h1).intersection(eligible(old_h2)).intersection(usable[0]).intersection(usable[1])
    h1, h2 = old_h1.join(flex_h1), old_h2.join(flex_h2)
    return {
        "households": len(ids),
        "metrics": {
            name: retrieval_metrics(h1.loc[ids, cols], h2.loc[ids, cols])
            for name, cols in variants.items()
        },
    }


def label_flex(item):
    if isinstance(item, dict):
        return {key.replace("hourly", "weekly_flex"): label_flex(value) for key, value in item.items()}
    if isinstance(item, list):
        return [label_flex(value) for value in item]
    return item


def evaluate(project):
    directory = project / "data/processed/ukds-7857"
    old = pd.read_csv(directory / "baseline_daily_features.csv", index_col="Household_id")
    weekly = pd.read_parquet(directory / "baseline_weekly_flexibility.parquet")
    assert old.index.equals(weekly.index)
    flex = weekly.loc[:, ~weekly.columns.str.endswith("_valid_weeks")]
    sets = select_variants(old)
    variants = {
        "five_period_shape": sets["shape"],
        "five_period_volume_and_shape": sets["volume_and_shape"],
        "hourly_shape": flex.columns.tolist(),
        "hourly_volume_and_shape": sets["volume"] + flex.columns.tolist(),
    }
    return label_flex({
        "feature_counts": {name: len(cols) for name, cols in variants.items()},
        "knn": retrieval(project, old, flex, variants),
        "cost_forecast": cost_comparison(project, flex, variants),
        "tariff_group": group_comparison(project, flex, variants),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
