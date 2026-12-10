"""Compare event ATEs across feature sets and with the raw group contrast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, METHODS, POOLED, PROPENSITY_FLOOR, SEED, START,
    average_estimates, estimating_terms, feature_sets, interval, match, measure,
    nuisance_predictions, outcomes, read_calendar,
)

VARIANTS = ("history", "survey", "history_and_survey")


def propensity_diagnostics(propensity, treated):
    clipped = np.clip(propensity, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    groups = {}
    for group, mask, probabilities in (("control", ~treated, 1 - clipped),
                                       ("dynamic", treated, clipped)):
        weights = 1 / probabilities[mask]
        groups[group] = {
            "propensity_p05_p50_p95": np.quantile(propensity[mask], [.05, .5, .95]).tolist(),
            "clipped": int(np.count_nonzero(propensity[mask] != clipped[mask])),
            "ate_weight_ess": float(weights.sum()**2 / np.sum(weights**2)),
        }
    return {"propensity_roc_auc_oof": roc_auc_score(treated, propensity), "overlap": groups}


def compare(y, treated, fitted):
    raw = y[treated].mean(axis=0) - y[~treated].mean(axis=0)
    terms = [estimating_terms(y, treated, m0, m1, e, PROPENSITY_FLOOR) for m0, m1, e in fitted]
    adjusted = np.stack([average_estimates(items) for items in terms])
    control, dynamic = np.flatnonzero(~treated), np.flatnonzero(treated)
    rng = np.random.default_rng(SEED)
    raw_draws = np.empty((BOOTSTRAPS, len(POOLED)))
    adjusted_draws = np.empty((BOOTSTRAPS, *adjusted.shape))
    for draw in range(BOOTSTRAPS):
        co = rng.choice(control, len(control), replace=True)
        tr = rng.choice(dynamic, len(dynamic), replace=True)
        raw_draws[draw] = y[tr].mean(axis=0) - y[co].mean(axis=0)
        indices = np.concatenate((co, tr))
        for i, items in enumerate(terms):
            adjusted_draws[draw, i] = average_estimates(tuple(term[indices] for term in items))
    return raw, raw_draws, adjusted, adjusted_draws


def evaluate(project):
    output = project / "output/eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    saved = json.loads((output / "event-ate.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The benchmark must use the original event calendar")
    readings = measure(project, dates, events)
    frame, features = feature_sets(project / "data/processed/ukds-7857", outcomes(readings, events).dropna())
    y = frame[list(POOLED)].to_numpy()
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if counts != saved["households"]:
        raise ValueError("The benchmark must use the original household sample")

    fitted = [nuisance_predictions(frame[features[variant]], y, treated) for variant in VARIANTS]
    diagnostics = {variant: {"features": features[variant], **propensity_diagnostics(fit[2], treated)}
                   for variant, fit in zip(VARIANTS, fitted)}
    answered = frame[features["survey"]].notna().any(axis=1).to_numpy()
    raw, raw_draws, adjusted, adjusted_draws = compare(y, treated, fitted)

    comparison = {}
    for j, key in enumerate(POOLED):
        np.testing.assert_allclose(raw[j], saved["ate"][key]["raw_difference"], atol=1e-10)
        values = {"unadjusted": interval(raw[j], raw_draws[:, j]), "held_out_rmse": {}}
        for i, (variant, (m0, m1, _)) in enumerate(zip(VARIANTS, fitted)):
            methods = {}
            reference = prior["models"][variant]["outcomes"][key]
            np.testing.assert_allclose(adjusted[i, 0, j], reference["ate"], rtol=2e-6, atol=1e-8)
            for k, method in enumerate(METHODS):
                point, draws = adjusted[i, k, j], adjusted_draws[:, i, k, j]
                result = interval(point, draws)
                if variant == "history":
                    previous = saved["ate"][key][method]
                    np.testing.assert_allclose(point, previous["estimate"], rtol=2e-6, atol=1e-8)
                    np.testing.assert_allclose(result["ci95"], previous["ci95"], rtol=2e-6, atol=1e-8)
                result["change_vs_unadjusted"] = interval(point - raw[j], draws - raw_draws[:, j])
                methods[method] = result
            values[f"with_{variant}"] = methods
            scores = reference["factual_prediction"]
            for group, mask, prediction in (("control", ~treated, m0), ("dynamic", treated, m1)):
                rmse = np.sqrt(np.mean((y[mask, j] - prediction[mask, j]) ** 2))
                np.testing.assert_allclose(rmse, scores[group]["xgboost"]["rmse"], rtol=2e-6)
            values["held_out_rmse"][variant] = scores
        comparison[key] = values

    return {
        "households": counts,
        "bootstrap_draws": BOOTSTRAPS,
        "propensity_floor": PROPENSITY_FLOOR,
        "survey_coverage": {
            "at_least_one_answer": {"control": int(answered[~treated].sum()), "dynamic": int(answered[treated].sum())},
            "availability_only_roc_auc": roc_auc_score(treated, answered),
        },
        "feature_sets": diagnostics,
        "outcomes": comparison,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
