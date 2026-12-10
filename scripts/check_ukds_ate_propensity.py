"""Audit the main ATE nuisance models and compare against constant-propensity weights."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_ate_report import boosted_nuisance, household_features
from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, POOLED, SEED, START, interval
from evaluate_ukds_event_ate_benchmark import compare
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-ate-report.json").read_text())["full_sample"]
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The events differ from the main analysis")

    frame, history, survey, _, _, _ = household_features(project, outcomes(measure(project, dates, events), events))
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "flat": int((~treated).sum())}
    if counts != reference["households"]:
        raise ValueError("The household sample differs from the main analysis")
    y = frame[list(POOLED)].to_numpy()
    base_e, base_y = np.empty(len(y)), np.empty_like(y)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(y, treated):
        base_e[validation] = treated[training].mean()
        for arm in (False, True):
            base_y[validation[treated[validation] == arm]] = y[training[treated[training] == arm]].mean(axis=0)

    result = {}
    for model, columns in (("history", history), ("all", history + survey + ["has_selected_survey_response"])):
        if columns != reference["features"][model]:
            raise ValueError("The feature set differs from the main analysis")
        m0, m1, e = boosted_nuisance(frame[columns], y, treated)
        const_fit = (m0, m1, base_e)
        raw, _, adjusted, draws = compare(y, treated, [(m0, m1, e), const_fit])
        auc = roc_auc_score(treated, e)
        np.testing.assert_allclose(auc, reference["diagnostics"][model]["propensity_roc_auc_oof"], atol=1e-12)
        factual = np.where(treated[:, None], m1, m0)
        check, outcomes_by_model = {}, {}
        for j, key in enumerate(POOLED):
            known = reference["outcomes"][key][model]["aipw"]["estimate"]
            np.testing.assert_allclose(adjusted[0, 1, j], known, atol=1e-9)
            check[key] = {}
            for arm, mask in (("dynamic", treated), ("flat", ~treated)):
                rmse = lambda pred: float(np.sqrt(np.mean((pred[mask, j] - y[mask, j])**2)))
                model_rmse, baseline_rmse = rmse(factual), rmse(base_y)
                check[key][arm] = {"rmse": model_rmse, "mean_baseline_rmse": baseline_rmse,
                                   "relative_rmse_change": model_rmse / baseline_rmse - 1}
            outcomes_by_model[key] = {
                "raw_difference": float(raw[j]), "aipw_xgboost_propensity": interval(adjusted[0, 1, j], draws[:, 0, 1, j]),
                "aipw_constant_propensity": interval(adjusted[1, 1, j], draws[:, 1, 1, j]),
                "xgboost_minus_constant": interval(adjusted[0, 1, j] - adjusted[1, 1, j],
                                                   draws[:, 0, 1, j] - draws[:, 1, 1, j]),
            }
        result[model] = {"auc": float(auc), "brier": float(brier_score_loss(treated, e)),
                         "calibration": [{"predicted": float(e[g].mean()), "observed": float(treated[g].mean())}
                                         for g in np.array_split(np.argsort(e), 10)],
                         "outcome_model_diagnostics": check, "effects": outcomes_by_model}
    return {"households": counts, "constant_propensity_brier": float(brier_score_loss(treated, base_e)), "models": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
