"""Build robust hourly weekly profiles and benchmark their predictive value."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from build_ukds_daily_features import END as PRE_END, PERIODS, START as PRE_START, iter_household_profiles
from evaluate_ukds_event_ate import (
    END, HALF_HOUR, N_FOLDS, POOLED, SEED, START, feature_sets, match, measure,
    nuisance_predictions, outcomes, read_calendar,
)
from evaluate_ukds_event_xgb_propensity import boosted_propensity


LOW_WEEK_RATIO = .50
MIN_WEEKS = 8
STABILITY = (
    "weekly_volume_relative_mad", "weekly_shape_mean_distance", "weekly_shape_p90_distance",
    "weekly_weekday_evening_share_sd", "weekly_weekend_evening_share_sd", "weekly_weekend_share_sd",
)


def standard_weeks(days, weekend, readings):
    starts = days.tz_localize(None).to_period("W-SUN").start_time
    weeks = []
    evening = slice(*next((lo, hi) for name, lo, hi in PERIODS if name == "evening_peak"))
    for start in starts.unique():
        selected = np.flatnonzero(starts == start)
        if len(selected) != 7 or weekend[selected[:5]].any():
            continue
        hourly = readings[:, selected].reshape(len(readings), 7, 24, 2).sum(axis=-1)
        weeks.append(hourly)
    return np.stack(weeks, axis=1), evening


def share_sd(part, total):
    valid = total > 0
    return float((part[valid] / total[valid]).std(ddof=1)) if valid.sum() > 1 else np.nan


def stability(weeks, totals, evening):
    if len(weeks) < MIN_WEEKS:
        return np.full(len(STABILITY), np.nan)
    volume = np.median(totals)
    shape = weeks.reshape(len(weeks), -1) / totals[:, None]
    distance = .5 * np.abs(shape - shape.mean(axis=0)).sum(axis=1)
    weekday_use = weeks[:, :5].sum(axis=(1, 2))
    weekend_use = weeks[:, 5:].sum(axis=(1, 2))
    return [
        np.median(np.abs(totals - volume)) / volume,
        distance.mean(), np.quantile(distance, .90),
        share_sd(weeks[:, :5, evening].sum(axis=(1, 2)), weekday_use),
        share_sd(weeks[:, 5:, evening].sum(axis=(1, 2)), weekend_use),
        share_sd(weekend_use, totals),
    ]


def feature_frame(project, *, start=PRE_START, end=PRE_END):
    parts = []
    for ids, days, weekend, readings in iter_household_profiles(project, start, end):
        weeks, evening = standard_weeks(days, weekend, readings)
        rows = []
        for family in weeks:
            complete = family[np.isfinite(family).all(axis=(1, 2))]
            volumes = complete.sum(axis=(1, 2))
            if len(volumes):
                low = volumes < LOW_WEEK_RATIO * np.median(volumes)
            else:
                low = np.zeros(0, dtype=bool)
            positive = volumes > 0
            included = positive & ~low
            rows.append([
                len(weeks[0]), len(complete), int(low.sum()), int(included.sum()),
                *stability(complete[included], volumes[included], evening),
                *stability(complete[positive], volumes[positive], evening),
            ])
        columns = ["calendar_weeks", "complete_weeks", "low_weeks", "retained_weeks",
                   *STABILITY, *(f"unfiltered_{name}" for name in STABILITY)]
        parts.append(pd.DataFrame(rows, columns=columns, index=pd.Index(ids, name="Household_id")))
    return pd.concat(parts, verify_integrity=True).sort_index()


def baseline_predictions(y, treated):
    predicted = np.empty_like(y)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(y, treated):
        for label in (False, True):
            train = training[treated[training] == label]
            test = validation[treated[validation] == label]
            predicted[test] = y[train].mean(axis=0)
    return predicted


def predictions(x, y, treated, baseline):
    m0, m1, logistic = nuisance_predictions(x, y, treated)
    boosted = boosted_propensity(x, treated)
    predicted = np.where(treated[:, None], m1, m0)
    score = {}
    for group, mask in (("dynamic", treated), ("control", ~treated)):
        errors = np.sqrt(np.mean((y[mask] - predicted[mask])**2, axis=0))
        constant = np.sqrt(np.mean((y[mask] - baseline[mask])**2, axis=0))
        score[group] = {
            label: {"rmse": float(rmse), "baseline_rmse": float(base), "relative_rmse_change": float(rmse / base - 1)}
            for label, rmse, base in zip(POOLED, errors, constant)
        }
    return {
        "tariff_choice": {name: {"roc_auc": roc_auc_score(treated, p), "brier": brier_score_loss(treated, p)}
                          for name, p in (("logistic", logistic), ("xgboost", boosted))},
        "outcome_prediction": score,
    }


def evaluate(project, weekly):
    saved = json.loads((project / "output" / "eda" / "event-ate-benchmark.json").read_text())
    reference = json.loads((project / "output" / "eda" / "event-tlearner.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != reference["used_events"] or excluded != reference["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, features = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    frame = frame.join(weekly, validate="one_to_one")
    if frame["calendar_weeks"].isna().any():
        raise ValueError("Unexpected household keys")
    treated = frame.index.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if household_counts != saved["households"]:
        raise ValueError("Unexpected change to the event analysis sample")
    y = frame[list(POOLED)].to_numpy()
    baseline = baseline_predictions(y, treated)
    variants = {
        "history": features["history"],
        "weekly_stability": list(STABILITY),
        "weekly_stability_unfiltered": [f"unfiltered_{name}" for name in STABILITY],
        "history_and_weekly_stability": features["history"] + list(STABILITY),
    }
    scores = {name: {"columns": columns, **predictions(frame[columns], y, treated, baseline)}
              for name, columns in variants.items()}
    for key in POOLED:
        for group in ("dynamic", "control"):
            old = saved["outcomes"][key]["held_out_rmse"]["history"][group]
            new = scores["history"]["outcome_prediction"][group][key]
            np.testing.assert_allclose([new["rmse"], new["baseline_rmse"]],
                                       [old["xgboost"]["rmse"], old["constant"]["rmse"]], rtol=2e-6)
    return {
        "households": household_counts, "folds": N_FOLDS, "baseline_dates": [PRE_START, PRE_END],
        "low_week_ratio": LOW_WEEK_RATIO, "minimum_weeks": MIN_WEEKS,
        "coverage": {
            "calendar_weeks": int(frame["calendar_weeks"].iat[0]),
            "households_with_stability_features": int(frame[list(STABILITY)].notna().all(axis=1).sum()),
            "households_with_low_weeks": int(frame["low_weeks"].gt(0).sum()),
            "low_weeks": int(frame["low_weeks"].sum()),
            "complete_weeks": int(frame["complete_weeks"].sum()),
            "retained_weeks_quantiles_p10_p50_p90": frame["retained_weeks"].quantile([.1, .5, .9]).tolist(),
        },
        "variants": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--features", type=Path, required=True)
    args = parser.parse_args()
    weekly = feature_frame(args.project)
    weekly.to_parquet(args.features)
    print(json.dumps(evaluate(args.project, weekly), indent=2, allow_nan=False))
