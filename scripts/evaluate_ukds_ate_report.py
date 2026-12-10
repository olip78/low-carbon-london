"""Estimate the four event effects for the full and complete-questionnaire samples."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, METHODS, N_FOLDS, POOLED, PROPENSITY_FLOOR,
    SEED, START, feature_sets, interval, match, measure, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import compare, propensity_diagnostics
from evaluate_ukds_event_survey_flag import flag_predictions
from evaluate_ukds_event_xgb_propensity import XGB_OPTIONS
from evaluate_ukds_nine_survey_answers import core_answers

HISTORY_TABLES = (
    "hourly_features", "weekend_weekday_ratios", "weekly_stability", "harmonics", "day_types",
)
OUTCOME_OPTIONS = dict(n_estimators=180, max_depth=3, learning_rate=.04,
                       reg_lambda=8, random_state=SEED, n_jobs=2)


def boosted_fold(training, y, dynamic, query):
    categorical = list(training.select_dtypes(exclude=[np.number]).columns)
    numeric = list(training.select_dtypes(include=[np.number]).columns)
    encoder = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
        ("numeric", "passthrough", numeric),
    ])
    train = encoder.fit_transform(training)
    test = encoder.transform(query)
    e = XGBClassifier(**XGB_OPTIONS).fit(train, dynamic).predict_proba(test)[:, 1]
    m0, m1 = np.empty((len(query), y.shape[1])), np.empty((len(query), y.shape[1]))
    for j, target in enumerate(y.T):
        for mask, prediction in ((~dynamic, m0), (dynamic, m1)):
            model = XGBRegressor(**OUTCOME_OPTIONS).fit(train[mask], target[mask])
            prediction[:, j] = model.predict(test)
    return m0, m1, e


def boosted_nuisance(x, y, treated):
    m0, m1 = np.empty_like(y), np.empty_like(y)
    e = np.empty(len(x))
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in cv.split(x, treated):
        m0[validation], m1[validation], e[validation] = boosted_fold(
            x.iloc[training], y[training], treated[training], x.iloc[validation])
    return m0, m1, e


def estimate(frame, features, answered=None):
    y = frame[list(POOLED)].to_numpy()
    treated = frame.index.str.startswith("D")
    fits = {name: boosted_nuisance(frame[columns], y, treated) for name, columns in features.items()}
    if answered is not None:
        fits["answer_flag"] = flag_predictions(answered, y, treated)

    raw, raw_draws, adjusted, draws = compare(y, treated, list(fits.values()))
    results = {}
    for j, key in enumerate(POOLED):
        results[key] = {"unadjusted": interval(raw[j], raw_draws[:, j])}
        for k, variant in enumerate(fits):
            results[key][variant] = {
                method: interval(adjusted[k, i, j], draws[:, k, i, j])
                for i, method in enumerate(METHODS) if method in ("aipw", "tmle")
            }
    return {
        "households": {"dynamic": int(treated.sum()), "flat": int((~treated).sum())},
        "features": features,
        "diagnostics": {name: propensity_diagnostics(fit[2], treated) for name, fit in fits.items()},
        "outcomes": results,
    }


def household_features(project, event_outcomes):
    directory = project / "data/processed/ukds-7857"
    frame, selected = feature_sets(directory, event_outcomes.dropna())
    history = list(selected["history"])
    for suffix in HISTORY_TABLES:
        block = pd.read_parquet(directory / f"baseline_{suffix}.parquet")
        columns = block.columns[~block.columns.str.endswith(("_valid_weeks", "_valid_days"))]
        if suffix == "weekly_stability":
            columns = columns.drop(["calendar_weeks", "complete_weeks", "low_weeks", "retained_weeks"])
        frame = frame.join(block[columns], validate="one_to_one")
        history.extend(columns.tolist())

    answered = frame[selected["survey"]].notna().any(axis=1).to_numpy()
    core = core_answers(directory).reindex(frame.index)
    complete = core.notna().all(axis=1)
    core = core.add_prefix("core_")
    frame = frame.join(core, validate="one_to_one").assign(has_selected_survey_response=answered.astype(int))
    # Keep one dwelling-type encoding. The core survey fields extend the earlier selection.
    survey = [col for col in selected["survey"] if col != "dwelling_type"] + core.columns.tolist()
    for col in [*history, *survey]:
        if not pd.api.types.is_numeric_dtype(frame[col]):
            frame[col] = frame[col].astype("string").fillna("__missing__").astype(object)

    return frame, history, survey, core.columns.tolist(), complete, answered


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The event windows differ from the original analysis")

    y = outcomes(measure(project, dates, events), events)
    frame, history, survey, core_columns, complete, answered = household_features(project, y)
    full = estimate(frame, {"history": history, "all": history + survey + ["has_selected_survey_response"]},
                    answered=answered)
    nine = estimate(frame.loc[complete], {"history": history, "history_and_nine": history + core_columns})
    if full["households"] != {"dynamic": 817, "flat": 3071} or nine["households"] != {"dynamic": 575, "flat": 1034}:
        raise ValueError("The household samples differ from the original analyses")
    for key in POOLED:
        np.testing.assert_allclose(full["outcomes"][key]["unadjusted"]["estimate"],
                                   prior["observed_difference"][key], atol=1e-10)
    return {
        "events": dict(Counter(meta["kind"] for meta, _, _ in events)),
        "folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS, "seed": SEED,
        "interval_method": "Stratified household percentile bootstrap with fixed event calendar and fixed out-of-fold nuisance predictions. TMLE targeting is repeated in each draw.",
        "propensity_floor": PROPENSITY_FLOOR, "propensity_options": XGB_OPTIONS,
        "outcome_options": OUTCOME_OPTIONS,
        "full_sample": full, "nine_answers": nine,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
