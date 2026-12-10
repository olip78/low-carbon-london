"""Benchmark daily Fourier features with a within-baseline calendar trend."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_ukds_daily_features import END as PRE_END, START as PRE_START, iter_household_profiles
from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, POOLED, START, feature_sets, match, measure, outcomes, read_calendar
from evaluate_ukds_weekly_stability import baseline_predictions, predictions


HARMONICS = 3
MIN_KWH = .1
MIN_DAYS = 12
MIN_SPAN_DAYS = 60
REFERENCE_DATE = pd.Timestamp("2012-10-01")
DAY_TYPES = ("weekday", "weekend_holiday")
COEFFICIENTS = tuple(f"{wave}_{k}" for k in range(1, HARMONICS + 1) for wave in ("cos", "sin"))


def harmonic_basis():
    angle = 2 * np.pi * (np.arange(48) + .5) / 48
    return np.column_stack([wave(k * angle) for k in range(1, HARMONICS + 1)
                            for wave in (np.cos, np.sin)])


def summarize(coefficients, relative_days):
    n = len(relative_days)
    # Use the same coverage rule for both models and interpolate at a common reference date.
    if n < MIN_DAYS or np.ptp(relative_days) < MIN_SPAN_DAYS or not relative_days.min() <= 0 <= relative_days.max():
        empty = np.full(len(COEFFICIENTS) + 1, np.nan)
        return empty, empty, n
    centered = coefficients - coefficients.mean(axis=0)
    design = np.column_stack([np.ones(n), relative_days / MIN_SPAN_DAYS])
    fit = np.linalg.lstsq(design, coefficients, rcond=None)[0]
    residual = coefficients - design @ fit
    base = np.r_[coefficients.mean(axis=0), np.sqrt(np.sum(centered**2) / (n - 1))]
    detrended = np.r_[fit[0], np.sqrt(np.sum(residual**2) / (n - 2))]
    return base, detrended, n


def column_names(model):
    return [f"{model}_{day_type}_{item}" for day_type in DAY_TYPES for item in (*COEFFICIENTS, "dispersion")]


def feature_frame(project, *, start=PRE_START, end=PRE_END, reference_date=REFERENCE_DATE):
    parts = []
    basis = harmonic_basis()
    for ids, days, weekend, readings in iter_household_profiles(project, start, end):
        relative_days = (days.tz_localize(None) - reference_date).days.to_numpy()
        total = readings.sum(axis=2)
        valid = np.isfinite(total) & (total >= MIN_KWH)
        share = np.divide(48 * readings, total[..., None], out=np.zeros_like(readings), where=valid[..., None])
        coefficients = share @ (2 * basis / 48)
        rows = []
        for family, family_valid in zip(coefficients, valid):
            partitions = []
            for selected in (~weekend, weekend):
                usable = selected & family_valid
                partitions.append(summarize(family[usable], relative_days[usable]))
            base, detrended, counts = zip(*partitions)
            rows.append(np.r_[np.concatenate(base), np.concatenate(detrended), counts])
        names = column_names("fixed") + column_names("detrended") + [f"{kind}_valid_days" for kind in DAY_TYPES]
        parts.append(pd.DataFrame(rows, columns=names, index=pd.Index(ids, name="Household_id")))
    return pd.concat(parts, verify_integrity=True).sort_index()


def evaluate(project, harmonics):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "weekly-stability-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, features = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    if not frame.index.isin(harmonics.index).all():
        raise ValueError("Unexpected household keys")
    frame = frame.join(harmonics, validate="one_to_one")
    treated = frame.index.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if household_counts != reference["households"]:
        raise ValueError("Unexpected change to the event analysis sample")
    y = frame[list(POOLED)].to_numpy()
    baseline = baseline_predictions(y, treated)
    variants = {
        "harmonics_fixed_shape": column_names("fixed"),
        "harmonics_detrended_shape": column_names("detrended"),
        "history_and_harmonics_detrended": features["history"] + column_names("detrended"),
    }
    scores = {name: {"columns": columns, **predictions(frame[columns], y, treated, baseline)}
              for name, columns in variants.items()}
    scores["history"] = reference["variants"]["history"]
    return {
        "households": household_counts, "folds": N_FOLDS, "baseline_dates": [PRE_START, PRE_END],
        "reference_date": str(REFERENCE_DATE.date()), "harmonics": HARMONICS, "min_kwh": MIN_KWH,
        "min_days_per_type": MIN_DAYS, "min_span_days": MIN_SPAN_DAYS,
        "coverage": {"households_with_both_day_types": int(frame[column_names("detrended")].notna().all(axis=1).sum()),
                     "valid_days_median": {kind: float(frame[f"{kind}_valid_days"].median()) for kind in DAY_TYPES}},
        "variants": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--features", type=Path, required=True)
    args = parser.parse_args()
    features = feature_frame(args.project)
    features.to_parquet(args.features)
    print(json.dumps(evaluate(args.project, features), indent=2, allow_nan=False))
