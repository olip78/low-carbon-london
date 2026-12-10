"""Compare X- and DR-learners by SB duration using cross-fitted household effects."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from evaluate_ukds_event_tlearner import (
    END, HALF_HOUR, N_FOLDS, SEED, START, feature_sets, fit_xgb,
    iter_event_outcomes, match, measure, outcomes, read_calendar,
)
from evaluate_ukds_sb_duration_tlearner import TAGS
from evaluate_ukds_tariff_did import preparation

BOOTSTRAPS = 4000
PROPENSITY_FLOOR = .03


def propensity_model(x, d):
    return make_pipeline(preparation(x.columns), LogisticRegression(C=1., max_iter=1000)).fit(x, d)


def outcome_models(x, y, d):
    return [fit_xgb(x.iloc[mask], y[mask], ()) for mask in (~d, d)]


def pseudo_outcomes(x, y, d):
    scores = np.empty(len(y))
    inner = StratifiedKFold(n_splits=2, shuffle=True, random_state=SEED)
    for training, validation in inner.split(x, d):
        train, test = x.iloc[training], x.iloc[validation]
        e = propensity_model(train, d[training]).predict_proba(test)[:, 1]
        e = np.clip(e, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
        m0, m1 = (model.predict(test) for model in outcome_models(train, y[training], d[training]))
        dy, dy_d = y[validation], d[validation]
        scores[validation] = m1 - m0 + dy_d * (dy - m1) / e - (~dy_d) * (dy - m0) / (1 - e)
    return scores


def predictions(x, y, d):
    t, xl, dr, m0, propensity = np.empty((5, len(y)))
    outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in outer.split(x, d):
        train, test = x.iloc[training], x.iloc[validation]
        actual, treated = y[training], d[training]
        controls, dynamic = train.iloc[~treated], train.iloc[treated]
        control_model, dynamic_model = outcome_models(train, actual, treated)
        e = propensity_model(train, treated).predict_proba(test)[:, 1]
        tau0 = fit_xgb(controls, dynamic_model.predict(controls) - actual[~treated], ())
        tau1 = fit_xgb(dynamic, actual[treated] - control_model.predict(dynamic), ())
        standardized = fit_xgb(train, pseudo_outcomes(train, actual, treated), ())
        m0[validation] = control_model.predict(test)
        t[validation] = dynamic_model.predict(test) - m0[validation]
        xl[validation] = e * tau0.predict(test) + (1 - e) * tau1.predict(test)
        dr[validation] = standardized.predict(test)
        propensity[validation] = e
    return {"T-learner": t, "X-learner": xl, "DR-learner": dr}, m0, propensity


def interval(estimate, boot):
    return {"estimate": float(estimate), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def bootstrap(y, d, fits, trend, propensity, rng_seed=SEED):
    tr, co = y[d], y[~d]
    forecast = np.column_stack(list(fits.values()))
    treated_forecast, control_forecast = forecast[d], forecast[~d]
    residual = y - trend
    treated_residual, control_residual = residual[d], residual[~d]
    weights = propensity[~d] / (1 - propensity[~d])
    treated_share = d.mean()
    rng = np.random.default_rng(rng_seed)
    out = np.empty((BOOTSTRAPS, len(fits), 2))
    raw = np.empty(BOOTSTRAPS)
    adjusted = np.empty(BOOTSTRAPS)
    for k in range(BOOTSTRAPS):
        a = rng.integers(len(tr), size=len(tr))
        b = rng.integers(len(co), size=len(co))
        treated = treated_forecast[a].mean(axis=0)
        control = control_forecast[b].mean(axis=0)
        out[k, :, 0] = treated
        out[k, :, 1] = treated_share * treated + (1 - treated_share) * control
        raw[k] = tr[a].mean() - co[b].mean()
        adjusted[k] = treated_residual[a].mean() - np.average(control_residual[b], weights=weights[b])
    return {
        "raw": interval(tr.mean() - co.mean(), raw),
        "learners": {name: {"att": interval(cate[d].mean(), out[:, i, 0]),
                            "ate": interval(cate.mean(), out[:, i, 1])}
                     for i, (name, cate) in enumerate(fits.items())},
        "dr_adjusted_att": interval(treated_residual.mean() - np.average(control_residual, weights=weights), adjusted),
        "effective_control_households": float(weights.sum()**2 / (weights @ weights)),
        "propensity_below_floor": int((propensity < PROPENSITY_FLOOR).sum()),
    }


def calendar_bootstrap(events, values):
    """Resample collections of events that share one or more underlying dates."""
    blocks = []
    for i, (_, windows, references) in enumerate(events):
        days = set(pd.DatetimeIndex(np.concatenate(
            [piece for comparison in (windows, *references) for piece in comparison]
        )).normalize())
        shared = [block for block in blocks if days & block[0]]
        blocks = [block for block in blocks if not days & block[0]]
        blocks.append((set.union(days, *(block[0] for block in shared)),
                       [i, *(index for block in shared for index in block[1])]))
    result = {"blocks": len(blocks), "block_sizes": [len(indices) for _, indices in blocks]}
    if len(blocks) < 6:
        return {**result, "available": False}
    totals = np.array([values[indices].sum() for _, indices in blocks])
    sizes = np.array(result["block_sizes"])
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(blocks), size=(BOOTSTRAPS, len(blocks)))
    return {**result, "available": True, **interval(values.mean(), totals[draws].sum(axis=1) / sizes[draws].sum(axis=1))}


def evaluate(project, prior, expected):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    energy = measure(project, dates, events)
    common = outcomes(energy, events).dropna()
    frame, sets = feature_sets(project / "data/processed/ukds-7857", common)
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "control": int((~d).sum())}
    if counts != expected["households"] or sets != expected["features"]:
        raise ValueError("Unexpected change to the sample or features")
    subsets = {tag: [] for tag in TAGS}
    for details, delta in iter_event_outcomes(energy.loc[:, frame.index], events):
        if details["tag"] in subsets:
            subsets[details["tag"]].append(delta[0])

    event_groups = {tag: [event for event in events if event[0]["tag"] == tag] for tag in TAGS}
    strata = {}
    for tag, values in subsets.items():
        event_changes = np.stack(values)
        target = event_changes.mean(axis=0)
        raw_dates = event_changes[:, d].mean(axis=1) - event_changes[:, ~d].mean(axis=1)
        if len(values) != expected["strata"][tag]["events"]:
            raise ValueError("Unexpected event count")
        estimates = {}
        for name, columns in sets.items():
            x = frame[columns]
            fits, m0, e = predictions(x, target, d)
            interval_results = bootstrap(target, d, fits, m0, e)
            t = interval_results["learners"]["T-learner"]["att"]["estimate"]
            np.testing.assert_allclose(t, expected["strata"][tag]["models"][name]["signal_kwh"]["att"],
                                       rtol=2e-6, atol=1e-8)
            estimates[name] = interval_results
        leave_one_out = (raw_dates.sum() - raw_dates) / (len(raw_dates) - 1)
        strata[tag] = {
            "events": len(values),
            "calendar_bootstrap_raw": calendar_bootstrap(event_groups[tag], raw_dates),
            "event_contrast_range": [float(raw_dates.min()), float(raw_dates.max())],
            "event_leave_one_out_mean_range": [float(leave_one_out.min()), float(leave_one_out.max())],
            "features": estimates,
        }
    return {"households": counts, "bootstrap_draws": BOOTSTRAPS,
            "outer_household_folds": N_FOLDS, "inner_dr_folds": 2,
            "dr_training_propensity_floor": PROPENSITY_FLOOR, "strata": strata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    outputs = args.project / "output/eda"
    prior = json.loads((outputs / "event-tlearner.json").read_text())
    expected = json.loads((outputs / "sb-duration-tlearner.json").read_text())
    print(json.dumps(evaluate(args.project, prior, expected), indent=2, allow_nan=False))
