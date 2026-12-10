"""Build weekend-to-weekday consumption features and benchmark their predictive value."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_ukds_daily_features import END as PRE_END, PERIODS, START as PRE_START, iter_household_profiles
from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, POOLED, START, feature_sets, match, measure, outcomes, read_calendar
from evaluate_ukds_weekly_stability import LOW_WEEK_RATIO, MIN_WEEKS, baseline_predictions, predictions, standard_weeks


MIN_WEEKDAY_KWH = .1
WINDOWS = {"all_hours": slice(None), "daytime": slice(*next((lo, hi) for name, lo, hi in PERIODS if name == "daytime"))}
STATISTICS = ("ratio_of_means", "ratio_variance", "ratio_p10", "ratio_p90")
FEATURES = [f"weekend_weekday_{window}_{stat}" for window in WINDOWS for stat in STATISTICS]


def ratio_stats(day_use, retained):
    weekday = day_use[:, :, :5].mean(axis=-1)
    weekend = day_use[:, :, 5:].mean(axis=-1)
    valid = retained & (weekday >= MIN_WEEKDAY_KWH)
    sample = np.full((len(day_use), len(STATISTICS)), np.nan)
    counts = valid.sum(axis=1)
    for i in np.flatnonzero(counts >= MIN_WEEKS):
        work, rest = weekday[i, valid[i]], weekend[i, valid[i]]
        ratios = rest / work
        sample[i] = (rest.mean() / work.mean(), ratios.var(ddof=1), *np.quantile(ratios, [.1, .9]))
    return sample, counts


def feature_frame(project, *, start=PRE_START, end=PRE_END):
    parts = []
    for ids, days, weekend, readings in iter_household_profiles(project, start, end):
        weeks, _ = standard_weeks(days, weekend, readings)
        totals = weeks.sum(axis=(2, 3))
        complete = np.isfinite(totals)
        # Fully missing household windows remain masked throughout the feature calculation.
        typical = np.full(len(ids), np.nan)
        observed = complete.any(axis=1)
        typical[observed] = np.nanmedian(totals[observed], axis=1)
        retained = complete & (totals > 0) & (totals >= LOW_WEEK_RATIO * typical[:, None])
        columns = {}
        for window, hours in WINDOWS.items():
            features, counts = ratio_stats(weeks[..., hours].sum(axis=-1), retained)
            columns.update({f"weekend_weekday_{window}_{stat}": features[:, j]
                            for j, stat in enumerate(STATISTICS)})
            columns[f"weekend_weekday_{window}_valid_weeks"] = counts
        parts.append(pd.DataFrame(columns, index=pd.Index(ids, name="Household_id")))
    return pd.concat(parts, verify_integrity=True).sort_index()


def evaluate(project, ratios):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "history-blocks-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    if not frame.index.isin(ratios.index).all():
        raise ValueError("Unexpected household keys")
    frame = frame.join(ratios, validate="one_to_one")
    treated = frame.index.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    saved = reference["variants"]["full_history"]
    if household_counts != reference["households"] or selected["history"] != saved["columns"]:
        raise ValueError("Unexpected change to the history benchmark")
    y = frame[list(POOLED)].to_numpy()
    baseline = baseline_predictions(y, treated)
    variants = {"weekend_ratios": FEATURES, "history_and_weekend_ratios": selected["history"] + FEATURES}
    scores = {name: {"columns": columns, **predictions(frame[columns], y, treated, baseline)}
              for name, columns in variants.items()}
    scores["full_history"] = saved
    return {
        "households": household_counts, "folds": N_FOLDS, "baseline_dates": [PRE_START, PRE_END],
        "minimum_weeks": MIN_WEEKS, "low_week_ratio": LOW_WEEK_RATIO, "min_weekday_kwh": MIN_WEEKDAY_KWH,
        "coverage": {"homes_with_all_features": int(frame[FEATURES].notna().all(axis=1).sum()),
                     "median_valid_weeks": {name: float(frame[f"weekend_weekday_{name}_valid_weeks"].median())
                                            for name in WINDOWS}},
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
