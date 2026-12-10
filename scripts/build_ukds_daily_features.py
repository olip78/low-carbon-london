"""Build household features from the UKDS readings in July–December 2012."""

import argparse
import io
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
import pandas as pd


START = "2012-07-01"
END = "2013-01-01"
TIME_ZONE = "Europe/London"
HALF_HOUR = pd.Timedelta(minutes=30)
PERIODS = (
    ("night", 0, 6),
    ("morning", 6, 10),
    ("daytime", 10, 17),
    ("evening_peak", 17, 20),
    ("late_evening", 20, 24),
)
# England and Wales bank holidays in 2012.
HOLIDAYS = (
    "2012-01-02", "2012-04-06", "2012-04-09", "2012-05-07",
    "2012-06-04", "2012-06-05", "2012-08-27", "2012-12-25", "2012-12-26",
)


def load_window(archive, member, gmt_end):
    """Read the rows in the baseline window from one wide consumption table."""
    first = gmt_end[0].strftime("%Y-%m-%d %H:%M:%S").encode()
    last = gmt_end[-1].strftime("%Y-%m-%d %H:%M:%S").encode()
    data = io.BytesIO()
    with archive.open(member) as stream:
        data.write(stream.readline())
        for line in stream:
            timestamp = line.split(b",", 1)[0].strip()
            if first <= timestamp <= last:
                data.write(line)
    data.seek(0)
    frame = pd.read_csv(data, index_col="GMT", parse_dates=["GMT"])
    if frame.index.has_duplicates:
        repeated = frame.loc[frame.index.duplicated(keep=False)]
        if (repeated.groupby(level=0).nunique(dropna=False) > 1).any().any():
            raise ValueError(f"Conflicting duplicate timestamps in {member}")
        frame = frame.loc[~frame.index.duplicated()]
    if not frame.index.isin(gmt_end).all():
        raise ValueError(f"Off-grid timestamps in {member}")
    values = frame.reindex(gmt_end).to_numpy(dtype=float, copy=True)
    if np.isinf(values).any() or (values < 0).any():
        raise ValueError(f"Unexpected negative or infinite readings in {member}")
    return frame.columns, values


def interpolate_short_gaps(values):
    """Fill enclosed gaps of one or two observations along the GMT timeline."""
    missing = np.isnan(values)
    single = ~missing[:-2] & missing[1:-1] & ~missing[2:]
    left, right = np.nonzero(single)
    values[left + 1, right] = (values[left, right] + values[left + 2, right]) / 2

    double = ~missing[:-3] & missing[1:-2] & missing[2:-1] & ~missing[3:]
    left, right = np.nonzero(double)
    initial = values[left, right]
    increment = (values[left + 3, right] - initial) / 3
    values[left + 1, right] = initial + increment
    values[left + 2, right] = initial + 2 * increment


def summarize_day_type(row, label, daily_kwh, shape_days):
    prefix = f"profile_{label}_"
    row[prefix + "valid_days"] = len(daily_kwh)
    row[prefix + "daily_mean_kwh"] = daily_kwh.mean() if len(daily_kwh) else np.nan
    row[prefix + "daily_sd_kwh"] = daily_kwh.std(ddof=1) if len(daily_kwh) > 1 else np.nan
    row[prefix + "shape_days"] = len(shape_days)

    period_kwh = np.column_stack(
        [shape_days[:, start * 2:end * 2].sum(axis=1) for _, start, end in PERIODS]
    )
    shares = period_kwh / shape_days.sum(axis=1, keepdims=True)
    means = shares.mean(axis=0) if len(shares) else np.full(len(PERIODS), np.nan)
    deviations = shares.std(axis=0, ddof=1) if len(shares) > 1 else np.full(len(PERIODS), np.nan)
    for (period, _, _), mean, sd in zip(PERIODS, means, deviations):
        row[prefix + period + "_mean_share"] = mean
        row[prefix + period + "_sd_share"] = sd
    row[prefix + "mean_period_sd_share"] = deviations.mean()
    row[prefix + "p90_period_sd_share"] = np.quantile(deviations, 0.90)

    # Smooth each evening half-hour using its immediate neighbors, including at the edges.
    evening_start, evening_end = PERIODS[3][1] * 2, PERIODS[3][2] * 2
    active_evenings = shape_days[shape_days[:, evening_start:evening_end].sum(axis=1) > 0]
    neighbors = active_evenings[:, evening_start - 1:evening_end + 1]
    smoothed = np.lib.stride_tricks.sliding_window_view(neighbors, 3, axis=1).mean(axis=-1)
    peak_slots = np.isclose(smoothed, smoothed.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    minutes = (np.arange(evening_start, evening_end) + 0.5) * 30
    peak_minutes = (peak_slots @ minutes) / peak_slots.sum(axis=1)
    row[prefix + "peak_days"] = len(peak_minutes)
    row[prefix + "evening_peak_time_sd_minutes"] = (
        peak_minutes.std(ddof=1) if len(peak_minutes) > 1 else np.nan
    )


def summarize_household(household, readings, weekend, low_kwh):
    valid = np.isfinite(readings).all(axis=1)
    totals = readings.sum(axis=1).round(10)
    zero = totals == 0
    low = (totals > 0) & (totals < low_kwh)
    shape = valid & (totals >= low_kwh)
    count = valid.sum()
    row = {
        "Household_id": household,
        "profile_missing_days": int((~valid).sum()),
        "profile_zero_day_fraction": zero.sum() / count if count else np.nan,
        "profile_low_day_fraction": low.sum() / count if count else np.nan,
    }
    for label, days in (("weekday", ~weekend), ("weekend_holiday", weekend)):
        summarize_day_type(row, label, totals[valid & days], readings[shape & days])
    return row


def iter_household_profiles(project, start, end, *, interpolate_within_weeks=False):
    """Yield each tariff group's day-by-half-hour profiles for a local calendar window."""
    timeline = pd.date_range(start, end, freq=HALF_HOUR, tz=TIME_ZONE, inclusive="left")
    local_days = timeline.normalize()
    day_lengths = local_days.value_counts()
    standard_slots = local_days.isin(day_lengths.index[day_lengths.eq(48)])
    days = local_days[standard_slots].unique()
    weekend = (days.dayofweek >= 5) | days.tz_localize(None).isin(pd.to_datetime(HOLIDAYS))
    gmt_end = timeline.tz_convert(None) + HALF_HOUR
    boundaries = [0, len(timeline)]
    if interpolate_within_weeks:
        week = timeline.isocalendar().week.to_numpy()
        boundaries[1:1] = (np.flatnonzero(week[1:] != week[:-1]) + 1).tolist()

    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group in ("d", "n"):
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group}.csv")]
            ids, values = load_window(archive, member, gmt_end)
            for first, last in zip(boundaries, boundaries[1:]):
                interpolate_short_gaps(values[first:last])
            by_household = np.ascontiguousarray(values[standard_slots].T).reshape(len(ids), len(days), 48)
            del values
            yield ids, days, weekend, by_household
            del by_household


def build_features(project, low_kwh):
    rows = [
        summarize_household(household, readings, weekend, low_kwh)
        for ids, _, weekend, profiles in iter_household_profiles(project, START, END)
        for household, readings in zip(ids, profiles)
    ]
    features = pd.DataFrame.from_records(rows).set_index("Household_id").sort_index()
    household_ids = pd.read_csv(project / "data/processed/ukds-7857/households.csv", usecols=["Household_id"])
    expected_ids = pd.Index(household_ids["Household_id"]).sort_values()
    if not features.index.is_unique or not features.index.equals(expected_ids):
        raise ValueError("Feature IDs do not match the household table")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Override the default CSV destination")
    parser.add_argument("--low-kwh", type=float, default=0.1, help="Minimum daily kWh for shape features")
    args = parser.parse_args()
    if not np.isfinite(args.low_kwh) or args.low_kwh <= 0:
        parser.error("--low-kwh must be finite and positive")
    output = args.output or args.project / "data/processed/ukds-7857/baseline_daily_features.csv"
    features = build_features(args.project, args.low_kwh)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = Path(tmp) / output.name
        features.to_csv(result, float_format="%.10g")
        result.replace(output)
    print(f"{len(features):,} households, {len(features.columns)} columns plus Household_id")


if __name__ == "__main__":
    main()

