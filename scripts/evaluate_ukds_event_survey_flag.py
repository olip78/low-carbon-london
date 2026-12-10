"""Measure what survey values and usage history add to a survey-response flag."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, METHODS, N_FOLDS, POOLED, PROPENSITY_FLOOR, SEED, START,
    feature_sets, interval, match, measure, nuisance_predictions, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import compare, propensity_diagnostics
from evaluate_ukds_event_xgb_propensity import boosted_propensity


def flag_predictions(answered, y, treated):
    m0, m1 = np.empty_like(y), np.empty_like(y)
    e = np.empty(len(treated))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(y, treated):
        for status in (False, True):
            train = training[answered[training] == status]
            test = validation[answered[validation] == status]
            flat, dynamic = train[~treated[train]], train[treated[train]]
            if min(len(flat), len(dynamic)) == 0:
                raise ValueError("Both tariffs must be observed in each flag stratum and fold")
            e[test] = treated[train].mean()
            m0[test], m1[test] = y[flat].mean(axis=0), y[dynamic].mean(axis=0)
    return m0, m1, e


def diagnostics(fit, y, treated):
    m0, m1, e = fit
    factual = np.where(treated[:, None], m1, m0)
    rmse = {
        group: dict(zip(POOLED, np.sqrt(np.mean((y[mask] - factual[mask])**2, axis=0)).tolist()))
        for group, mask in (("dynamic", treated), ("control", ~treated))
    }
    return {**propensity_diagnostics(e, treated), "brier": brier_score_loss(treated, e),
            "factual_outcome_rmse": rmse}


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-ate-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    y = frame[list(POOLED)].to_numpy()
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if counts != reference["households"]:
        raise ValueError("Unexpected change to the event analysis sample")

    answered = frame[selected["survey"]].notna().any(axis=1).to_numpy()
    coverage = {"dynamic": int(answered[treated].sum()), "control": int(answered[~treated].sum())}
    if coverage != reference["survey_coverage"]["at_least_one_answer"]:
        raise ValueError("Unexpected change to survey coverage")
    expanded = frame[selected["history_and_survey"]].assign(has_selected_survey_response=answered.astype(int))
    flag_fit = flag_predictions(answered, y, treated)
    m0, m1, logistic = nuisance_predictions(expanded, y, treated)
    fits = {
        "flag_only": flag_fit,
        "flag_history_survey_logistic": (m0, m1, logistic),
        "flag_history_survey_xgboost": (m0, m1, boosted_propensity(expanded, treated)),
    }
    raw, _, adjusted, draws = compare(y, treated, list(fits.values()))
    np.testing.assert_array_equal(adjusted[1, 0], adjusted[2, 0])

    results = {}
    for j, key in enumerate(POOLED):
        old = reference["outcomes"][key]["unadjusted"]
        np.testing.assert_allclose(raw[j], old["estimate"], atol=1e-10)
        stratified = sum(
            mask.mean() * (y[mask & treated, j].mean() - y[mask & ~treated, j].mean())
            for mask in (~answered, answered)
        )
        result = {"unadjusted": old, "flag_standardization_full_sample": float(stratified)}
        for i, method in enumerate(METHODS):
            result[method] = {}
            for k, variant in enumerate(fits):
                result[method][variant] = interval(adjusted[k, i, j], draws[:, k, i, j])
                if k:
                    result[method][variant]["change_vs_flag_only"] = interval(
                        adjusted[k, i, j] - adjusted[0, i, j], draws[:, k, i, j] - draws[:, 0, i, j]
                    )
        results[key] = result

    return {
        "households": counts, "folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS,
        "propensity_floor": PROPENSITY_FLOOR, "households_with_answer": coverage,
        "tariff_probability_by_flag": {
            name: float(treated[mask].mean()) for name, mask in (("no_answer", ~answered), ("has_answer", answered))
        },
        "raw_binary_flag_auc": roc_auc_score(treated, answered),
        "feature_sets": {"flag_only": ["has_selected_survey_response"], "expanded": expanded.columns.tolist()},
        "diagnostics": {variant: diagnostics(fit, y, treated) for variant, fit in fits.items()},
        "outcomes": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
