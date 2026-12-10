"""Replace only the propensity model with XGBoost in the event ATE benchmark."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from xgboost import XGBClassifier

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, METHODS, N_FOLDS, POOLED, PROPENSITY_FLOOR, SEED, START,
    feature_sets, interval, match, measure, nuisance_predictions, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import VARIANTS, compare, propensity_diagnostics
from evaluate_ukds_tariff_did import preparation


XGB_OPTIONS = {
    "n_estimators": 180, "max_depth": 2, "learning_rate": .04, "min_child_weight": 10,
    "reg_lambda": 8, "eval_metric": "logloss", "random_state": SEED, "n_jobs": 2,
}


def boosted_propensity(x, treated):
    predicted = np.empty(len(treated))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(x, treated):
        model = make_pipeline(preparation(x.columns), XGBClassifier(**XGB_OPTIONS))
        model.fit(x.iloc[training], treated[training])
        predicted[validation] = model.predict_proba(x.iloc[validation])[:, 1]
    return predicted


def balance_summary(encoded, treated, propensity):
    p = np.clip(propensity, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    dynamic, control = encoded[treated], encoded[~treated]
    sd = np.sqrt((dynamic.var(axis=0) + control.var(axis=0)) / 2)
    comparable = sd > 0
    difference = (np.average(dynamic, weights=1 / p[treated], axis=0)
                  - np.average(control, weights=1 / (1 - p[~treated]), axis=0))
    smd = np.abs(difference[comparable] / sd[comparable])
    return {"columns_compared": len(smd), "mean_absolute_smd": float(smd.mean()),
            "max_absolute_smd": float(smd.max()), "above_0_1": int((smd > .1).sum())}


def fit_variant(x, y, treated, benchmark, variant):
    m0, m1, logistic = nuisance_predictions(x, y, treated)
    boosted = boosted_propensity(x, treated)
    _, _, estimates, draws = compare(y, treated, [(m0, m1, logistic), (m0, m1, boosted)])
    np.testing.assert_array_equal(estimates[0, 0], estimates[1, 0])
    encoded = preparation(x.columns).fit_transform(x)
    if issparse(encoded):
        encoded = encoded.toarray()

    diagnostics = {}
    for model, p in (("logistic", logistic), ("xgboost", boosted)):
        diagnostics[model] = {
            **propensity_diagnostics(p, treated),
            "brier": brier_score_loss(treated, p),
            "log_loss": log_loss(treated, p),
            "weighted_balance": balance_summary(encoded, treated, p),
        }
    diagnostics["unweighted_balance"] = balance_summary(encoded, treated, np.full(len(treated), treated.mean()))
    reference = benchmark["feature_sets"][variant]["propensity_roc_auc_oof"]
    np.testing.assert_allclose(diagnostics["logistic"]["propensity_roc_auc_oof"], reference, atol=1e-10)

    results = {}
    for j, key in enumerate(POOLED):
        results[key] = {}
        for i, method in enumerate(METHODS):
            if method == "t_learner":
                continue
            original, boost = estimates[:, i, j]
            logistic_ci = interval(original, draws[:, 0, i, j])
            saved = benchmark["outcomes"][key][f"with_{variant}"][method]
            np.testing.assert_allclose(original, saved["estimate"], rtol=2e-6, atol=1e-8)
            np.testing.assert_allclose(logistic_ci["ci95"], saved["ci95"], rtol=2e-6, atol=1e-8)
            results[key][method] = {
                "logistic": logistic_ci,
                "xgboost": interval(boost, draws[:, 1, i, j]),
                "xgboost_minus_logistic": interval(boost - original, draws[:, 1, i, j] - draws[:, 0, i, j]),
            }
    return {"propensity": diagnostics, "outcomes": results}


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    benchmark = json.loads((output / "event-ate-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, features = feature_sets(project / "data" / "processed" / "ukds-7857",
                                  outcomes(readings, events).dropna())
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if counts != benchmark["households"]:
        raise ValueError("Unexpected change to the event analysis sample")
    y = frame[list(POOLED)].to_numpy()
    return {
        "households": counts, "folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS,
        "propensity_floor": PROPENSITY_FLOOR, "xgboost_options": XGB_OPTIONS,
        "constant_propensity_brier": brier_score_loss(treated, np.full(len(treated), treated.mean())),
        "feature_sets": {variant: fit_variant(frame[features[variant]], y, treated, benchmark, variant)
                         for variant in VARIANTS},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
