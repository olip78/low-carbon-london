"""Summarize weekly variation in baseline demand shares by household."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from build_ukds_daily_features import END, PERIODS, START, iter_household_profiles


def mean(values, axis):
    count = np.isfinite(values).sum(axis=axis)
    return np.divide(np.nansum(values, axis=axis), count,
                     out=np.full(count.shape, np.nan), where=count > 0)


def weekly_sd(values):
    count = np.isfinite(values).sum(axis=1)
    centered = values - mean(values, axis=1)[:, None, :]
    return np.sqrt(np.divide(np.nansum(centered**2, axis=1), count - 1,
                             out=np.full(count.shape, np.nan), where=count > 1))


def summarize(ids, days, weekend, profiles):
    totals = profiles.sum(axis=2)
    valid = np.isfinite(totals) & (totals.round(10) >= 0.1)
    periods = np.stack([profiles[:, :, start*2:end*2].sum(axis=2)
                        for _, start, end in PERIODS], axis=2)
    periods[~valid] = 0
    week_start = days.tz_localize(None).to_period("W-SUN").start_time
    weeks = pd.date_range(week_start.min(), week_start.max(), freq="W-MON")
    weekly = {}
    for key, day_mask, threshold in (("weekday", ~weekend, 3), ("weekend_holiday", weekend, 2)):
        blocks = []
        for week in weeks:
            mask = (week_start == week) & day_mask
            volume = periods[:, mask].sum(axis=1)
            total = volume.sum(axis=1, keepdims=True)
            usable = valid[:, mask].sum(axis=1, keepdims=True) >= threshold
            blocks.append(np.divide(volume, total, out=np.full(volume.shape, np.nan), where=usable & (total > 0)))
        weekly[key] = np.stack(blocks, axis=1)
    work, rest = weekly.values()
    weekly["weekend_minus_weekday"] = rest - work
    features = {}
    for key, values in weekly.items():
        fresh = weekly_sd(values)
        features[f"{key}_valid_weeks"] = np.isfinite(values[..., 0]).sum(axis=1)
        for i, (period, _, _) in enumerate(PERIODS):
            features[f"{key}_{period}_weekly_sd_share"] = fresh[:, i]
    for key in ("weekday", "weekend_holiday"):
        values = weekly[key]
        features[f"{key}_mean_adjacent_week_shift"] = mean(
            .5 * np.abs(np.diff(values, axis=1)).sum(axis=2), axis=1,
        )
    features["mean_within_week_weekend_weekday_gap"] = mean(.5 * np.abs(rest - work).sum(axis=2), axis=1)
    return pd.DataFrame(features, index=pd.Index(ids, name="Household_id"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frames = [summarize(*group) for group in iter_household_profiles(args.project, START, END)]
    features = pd.concat(frames, verify_integrity=True).sort_index()
    directory = args.project / "data/processed/ukds-7857"
    ids = pd.read_csv(directory / "households.csv", usecols=["Household_id"])["Household_id"]
    if not features.index.equals(pd.Index(ids).sort_values()):
        raise ValueError("Unexpected household keys")
    output = args.output or directory / "baseline_weekly_flexibility.parquet"
    with TemporaryDirectory(dir=output.parent) as temp:
        draft = Path(temp) / output.name
        features.to_parquet(draft)
        draft.replace(output)


if __name__ == "__main__":
    main()

