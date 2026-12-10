"""Predict tariff choice among households with all selected survey fields present."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, SEED, START, feature_sets, interval, match, measure, outcomes, propensity_model, read_calendar
from evaluate_ukds_event_ate_benchmark import VARIANTS
from evaluate_ukds_event_xgb_propensity import boosted_propensity


BOOTSTRAPS = 2000


def forecast(x, treated, folds):
    logistic = np.empty(len(treated))
    for training, validation in folds:
        model = propensity_model(x.iloc[training], treated[training])
        logistic[validation] = model.predict_proba(x.iloc[validation])[:, 1]
    return np.column_stack((logistic, boosted_propensity(x, treated)))


def summarize(treated, predictions):
    estimates = np.array([roc_auc_score(treated, p) for p in predictions.T])
    tr, co = np.flatnonzero(treated), np.flatnonzero(~treated)
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, len(estimates)))
    for i in range(BOOTSTRAPS):
        selected = np.r_[rng.choice(tr, len(tr), replace=True), rng.choice(co, len(co), replace=True)]
        draws[i] = [roc_auc_score(treated[selected], p[selected]) for p in predictions.T]
    return estimates, draws


def counts(treated):
    return {"dynamic": int(treated.sum()), "control": int((~treated).sum())}


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-xgb-propensity.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    full_sample = counts(frame.index.str.startswith("D"))
    if full_sample != reference["households"]:
        raise ValueError("Unexpected change to the original sample")
    frame = frame.dropna(subset=selected["survey"])
    treated = frame.index.str.startswith("D")
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(frame, treated))
    constant = np.empty(len(treated))
    for train, test in folds:
        constant[test] = treated[train].mean()

    models = ("logistic", "xgboost")
    predicted = np.column_stack([forecast(frame[selected[name]], treated, folds) for name in VARIANTS])
    auc, draws = summarize(treated, predicted)
    results = {}
    for i, variant in enumerate(VARIANTS):
        results[variant] = {}
        for j, model in enumerate(models):
            position = i * len(models) + j
            p = predicted[:, position]
            results[variant][model] = {
                "roc_auc": interval(auc[position], draws[:, position]),
                "brier": brier_score_loss(treated, p),
                "log_loss": log_loss(treated, p),
                "full_sample_roc_auc": reference["feature_sets"][variant]["propensity"][model]["propensity_roc_auc_oof"],
                "roc_auc_change_vs_history": interval(auc[position] - auc[j], draws[:, position] - draws[:, j]),
            }
    return {
        "full_sample_households": full_sample, "complete_survey_households": counts(treated),
        "also_complete_history_households": counts(treated[frame[selected["history"]].notna().all(axis=1).to_numpy()]),
        "survey_fields": selected["survey"], "folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS,
        "constant_brier": brier_score_loss(treated, constant), "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
