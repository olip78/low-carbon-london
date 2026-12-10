"""Measure the predictive contribution of SB timing on unseen families and events."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from evaluate_ukds_ate_report import OUTCOME_OPTIONS, household_features
from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_sb_event_prediction import KINDS, event_record, model_scores


CALENDAR = ("starts_on_weekend", "starts_on_bank_holiday")
TIMING = ("signal_hours", "start_hour", "start_hour_sin", "start_hour_cos")


def metrics(response, pred, heldout_homes):
    overall = model_scores(response, pred)
    # Centre by event separately in each held-out household fold. These means
    # are used to measure within-event discrimination, never to train or predict.
    centered_y, centered_pred, mean_y, mean_pred = [], [], [], []
    for homes in heldout_homes:
        actual, predicted = response[:, homes], pred[:, homes]
        observed, fitted = actual.mean(axis=1), predicted.mean(axis=1)
        centered_y.append((actual - observed[:, None]).ravel())
        centered_pred.append((predicted - fitted[:, None]).ravel())
        mean_y.extend(observed)
        mean_pred.extend(fitted)
    return {
        "household_event": overall,
        "within_event": model_scores(np.concatenate(centered_y), np.concatenate(centered_pred)),
        "event_mean": model_scores(np.asarray(mean_y), np.asarray(mean_pred)),
    }


def predict(records, response, homes_x, *, extra_profiles=None, survey=None):
    n_events, n_homes = response.shape
    event_x = pd.DataFrame([r["attributes"] for r in records])
    categorical = list(homes_x.select_dtypes(exclude=[np.number]).columns)
    numeric = list(homes_x.select_dtypes(include=[np.number]).columns)
    event_folds = list(KFold(n_splits=N_FOLDS).split(records))
    home_folds = list(KFold(n_splits=2, shuffle=True, random_state=SEED).split(homes_x))
    models = ("train_mean", "household_and_day_type", "event_only", "household_and_event")
    if extra_profiles is not None:
        models = (*models, "cnn_and_survey_and_event")
        survey_encodings = []
        for train_homes, test_homes in home_folds:
            category = list(survey.select_dtypes(exclude=[np.number]).columns)
            number = list(survey.select_dtypes(include=[np.number]).columns)
            encoder = ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), category),
                ("numeric", "passthrough", number),
            ])
            survey_encodings.append((encoder.fit_transform(survey.iloc[train_homes]),
                                     encoder.transform(survey.iloc[test_homes])))
    preds = {name: np.full_like(response, np.nan) for name in models}
    fold_counts = []

    for train_events, test_events in event_folds:
        forbidden = set().union(*(records[i]["slots"] for i in test_events))
        eligible = np.array([i for i in train_events if not records[i]["slots"] & forbidden])
        if not len(eligible):
            raise ValueError("No training events after purging overlapping meter windows")
        fold_counts.append({"train": len(eligible), "test": len(test_events),
                            "purged": len(train_events) - len(eligible)})

        for fold, (train_homes, test_homes) in enumerate(home_folds):
            assert not np.intersect1d(train_homes, test_homes).size
            encoder = ColumnTransformer([
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
                ("numeric", "passthrough", numeric),
            ])
            fit_homes = encoder.fit_transform(homes_x.iloc[train_homes])
            query_homes = encoder.transform(homes_x.iloc[test_homes])
            train_y = response[np.ix_(eligible, train_homes)].ravel()
            query = np.ix_(test_events, test_homes)
            preds["train_mean"][query] = train_y.mean()

            event_cols = [*CALENDAR, *TIMING]
            context_train = np.repeat(event_x.iloc[eligible][event_cols].to_numpy(), len(train_homes), axis=0)
            context_test = np.repeat(event_x.iloc[test_events][event_cols].to_numpy(), len(test_homes), axis=0)
            home_train = np.tile(fit_homes, (len(eligible), 1))
            home_test = np.tile(query_homes, (len(test_events), 1))
            designs = (
                ("household_and_day_type", np.column_stack((home_train, context_train[:, :len(CALENDAR)])),
                 np.column_stack((home_test, context_test[:, :len(CALENDAR)]))),
                ("event_only", context_train, context_test),
                ("household_and_event", np.column_stack((home_train, context_train)),
                 np.column_stack((home_test, context_test))),
            )
            if extra_profiles is not None:
                embedding = extra_profiles[fold]
                covariates = survey_encodings[fold]
                fit, query_x = (np.column_stack((a, b)) for a, b in zip(embedding, covariates, strict=True))
                designs += (("cnn_and_survey_and_event",
                            np.column_stack((np.tile(fit, (len(eligible), 1)), context_train)),
                            np.column_stack((np.tile(query_x, (len(test_events), 1)), context_test))),)
            for name, train_x, test_x in designs:
                model = XGBRegressor(**OUTCOME_OPTIONS).fit(train_x, train_y)
                preds[name][query] = model.predict(test_x).reshape(len(test_events), len(test_homes))
    if any(not np.isfinite(values).all() for values in preds.values()):
        raise ValueError("Missing out-of-fold predictions")
    return {"event_folds": fold_counts,
            "scores": {name: metrics(response, pred, [test for _, test in home_folds]) for name, pred in preds.items()}}


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-ate-report.json").read_text())["full_sample"]
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The events differ from the main analysis")

    readings = measure(project, dates, events)
    frame, history, survey, _, _, _ = household_features(project, outcomes(readings, events))
    columns = history + survey + ["has_selected_survey_response"]
    homes = frame.loc[frame.index.str.startswith("D"), columns]
    if len(homes) != reference["households"]["dynamic"] or columns != reference["features"]["all"]:
        raise ValueError("The household sample or feature set differs from the main analysis")

    buckets = {kind: [] for kind in KINDS}
    for event, (meta, delta) in zip(events, iter_event_outcomes(readings.loc[:, homes.index], events), strict=True):
        if meta["kind"] in buckets:
            buckets[meta["kind"]].append((event_record(meta, event), delta[0]))

    results = {}
    for kind, rows in buckets.items():
        rows.sort(key=lambda entry: entry[0]["start_local"])
        records, deltas = zip(*rows, strict=True)
        results[kind] = {"events": len(records), **predict(records, np.asarray(deltas), homes)}
    return {"dynamic_households": len(homes), "features": columns, "base_event_features": CALENDAR,
            "added_event_features": TIMING, "model": OUTCOME_OPTIONS,
            "validation": "Crossed 5 contiguous event folds and 2 random household folds. No training event shares meter windows with test events.",
            "outcome": "Observed household event kWh minus its mean for matched no-signal windows",
            "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
