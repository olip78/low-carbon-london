"""Compare cross-fitted plug-in, AIPW and TMLE estimates of event ATE."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_event_tlearner import (
    END, HALF_HOUR, N_FOLDS, SEED, START, feature_sets, iter_event_outcomes,
    match, measure, outcomes, read_calendar,
)
from evaluate_ukds_sb_duration_tlearner import TAGS
from evaluate_ukds_sb_x_dr_learner import BOOTSTRAPS, PROPENSITY_FLOOR, interval, outcome_models, propensity_model

POOLED = ("sb_high_signal_kwh", "sb_low_signal_kwh", "cm_signal_kwh", "cm_share_pp")
METHODS = ("t_learner", "aipw", "tmle")


def nuisance_predictions(x, y, d):
    m0, m1 = np.empty_like(y), np.empty_like(y)
    e = np.empty(len(y))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(x, d):
        train, test = x.iloc[training], x.iloc[validation]
        e[validation] = propensity_model(train, d[training]).predict_proba(test)[:, 1]
        for j, target in enumerate(y.T):
            flat, dynamic = outcome_models(train, target[training], d[training])
            m0[validation, j] = flat.predict(test)
            m1[validation, j] = dynamic.predict(test)
    return m0, m1, e


def estimating_terms(y, d, m0, m1, e, floor):
    # Signed, continuous event outcomes permit a linear fluctuation (Gaussian working loss).
    p = np.clip(e, floor, 1 - floor)[:, None]
    d = d[:, None]
    clever = d / p - (~d) / (1 - p)
    weighted_residual = clever * (y - np.where(d, m1, m0))
    return m1 - m0, weighted_residual, clever**2, 1 / p + 1 / (1 - p)


def average_estimates(terms):
    base, correction, clever_squared, counterfactual_clever_gap = (term.mean(axis=0) for term in terms)
    fluctuation = correction / clever_squared
    return np.stack((base, base + correction, base + fluctuation * counterfactual_clever_gap))


def summarize(y, d, m0, m1, e):
    terms = estimating_terms(y, d, m0, m1, e, PROPENSITY_FLOOR)
    point = average_estimates(terms)
    # Bootstrap entire households at fixed group sizes and repeat the targeting step.
    groups = [np.flatnonzero(mask) for mask in (~d, d)]
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, *point.shape))
    for draw in range(BOOTSTRAPS):
        selected = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        draws[draw] = average_estimates(tuple(term[selected] for term in terms))
    sensitivities = {str(floor): average_estimates(estimating_terms(y, d, m0, m1, e, floor))
                     for floor in (.01, .05)}
    summaries = []
    for j in range(y.shape[1]):
        effect = {method: interval(point[i, j], draws[:, i, j]) for i, method in enumerate(METHODS)}
        effect["raw_difference"] = float(y[d, j].mean() - y[~d, j].mean())
        effect["floor_sensitivity"] = {floor: {"aipw": float(values[1, j]), "tmle": float(values[2, j])}
                                       for floor, values in sensitivities.items()}
        summaries.append(effect)
    return summaries


def evaluate(project, prior, by_duration):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    energy = measure(project, dates, events)
    common = outcomes(energy, events).dropna()
    frame, feature_groups = feature_sets(project / "data/processed/ukds-7857", common)
    x = frame[feature_groups["history"]]
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "control": int((~d).sum())}
    if counts != prior["households"]:
        raise ValueError("Unexpected change to the household sample")
    subsets = {tag: [] for tag in TAGS}
    for details, delta in iter_event_outcomes(energy.loc[:, frame.index], events):
        if details["tag"] in subsets:
            subsets[details["tag"]].append(delta[0])
    y = np.column_stack((frame[list(POOLED)].to_numpy(),
                        *[np.mean(subsets[tag], axis=0) for tag in TAGS]))
    m0, m1, e = nuisance_predictions(x, y, d)
    estimates = dict(zip((*POOLED, *TAGS), summarize(y, d, m0, m1, e)))
    for key in POOLED:
        saved = prior["models"]["history"]["outcomes"][key]["ate"]
        np.testing.assert_allclose(estimates[key]["t_learner"]["estimate"], saved, atol=1e-8, rtol=2e-6)
    for tag in TAGS:
        saved = by_duration["strata"][tag]["models"]["history"]["signal_kwh"]["ate"]
        np.testing.assert_allclose(estimates[tag]["t_learner"]["estimate"], saved, atol=1e-8, rtol=2e-6)
    return {
        "households": counts, "features": feature_groups["history"], "folds": N_FOLDS,
        "bootstrap_draws": BOOTSTRAPS, "propensity_floor": PROPENSITY_FLOOR,
        "propensity_range": [float(e.min()), float(e.max())],
        "clipped": int(((e < PROPENSITY_FLOOR) | (e > 1 - PROPENSITY_FLOOR)).sum()),
        "ate": estimates,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    outputs = args.project / "output/eda"
    prior = json.loads((outputs / "event-tlearner.json").read_text())
    durations = json.loads((outputs / "sb-duration-tlearner.json").read_text())
    print(json.dumps(evaluate(args.project, prior, durations), indent=2, allow_nan=False))
