"""Estimate event-by-event CM contrasts with and without pre-trial usage adjustment."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_cm_influence import event_checks, gap
from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, PROPENSITY_FLOOR, SEED, START,
    estimating_terms, feature_sets, interval, match, measure,
    nuisance_predictions, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import propensity_diagnostics
from evaluate_ukds_event_tlearner import iter_event_outcomes


def fit(history, response, treated, rng):
    n_events, n_metrics, n_homes = response.shape
    y = response.reshape(n_events * n_metrics, n_homes).T
    m0, m1, e = nuisance_predictions(history, y, treated)
    base, correction, _, _ = estimating_terms(y, treated, m0, m1, e, PROPENSITY_FLOOR)
    scores = base + correction
    control, dynamic = np.flatnonzero(~treated), np.flatnonzero(treated)
    draws = np.empty((BOOTSTRAPS, scores.shape[1]))
    for i in range(BOOTSTRAPS):
        co = rng.choice(control, len(control), replace=True)
        tr = rng.choice(dynamic, len(dynamic), replace=True)
        draws[i] = scores[np.concatenate((co, tr))].mean(axis=0)
    return (scores.mean(axis=0).reshape(n_events, n_metrics),
            draws.reshape(BOOTSTRAPS, n_events, n_metrics), propensity_diagnostics(e, treated))


def describe(points, draws, days, raw):
    return {
        "average_of_event_ates": interval(points.mean(), draws.mean(axis=1)),
        "unadjusted_average": float(raw.mean()),
        "event_intervals": {day: interval(p, ci) for day, p, ci in zip(days, points, draws.T)},
        "events_with_negative_estimate": int(np.count_nonzero(points < 0)),
        **event_checks(points, days),
    }


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    influence = json.loads((output / "cm-influence.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")

    readings = measure(project, dates, events)
    directory = project / "data" / "processed" / "ukds-7857"
    frame, features = feature_sets(directory, outcomes(readings, events).dropna())
    ids = frame.index
    treated = ids.str.startswith("D")
    survey = pd.read_csv(directory / "households.csv", index_col="Household_id",
                         usecols=["Household_id", "has_appliance_block"])
    flags = survey["has_appliance_block"].reindex(ids)
    if flags.isna().any():
        raise ValueError("Missing survey coverage flags")

    cm = [(meta["day"], delta[[0, 3]])
          for meta, delta in iter_event_outcomes(readings.loc[:, ids], events) if meta["kind"] == "cm"]
    days, response = zip(*cm)
    response = np.stack(response)
    keys = ("cm_signal_kwh", "cm_share_pp")
    np.testing.assert_allclose(response.mean(axis=0).T, frame[list(keys)].to_numpy(), atol=1e-10)
    rng = np.random.default_rng(SEED)
    fits = {}
    diagnostics = {}
    for label, selection in (("with_answers", flags.to_numpy()), ("without_answers", ~flags.to_numpy())):
        raw = gap(response[..., selection], treated[selection])
        points, draws, info = fit(frame.loc[selection, features["history"]],
                                  response[..., selection], treated[selection], rng)
        diagnostics[label] = info
        fits[label] = (points, draws, raw)
        for j, key in enumerate(keys):
            expected = influence["metrics"][key]["contrasts"][label]["by_event"]
            np.testing.assert_allclose(raw[:, j], [expected[day] for day in days], atol=1e-9)
    fits["with_minus_without_answers"] = tuple(a - b for a, b in zip(fits["with_answers"], fits["without_answers"]))
    return {
        "method": "cross-fitted AIPW, fitted separately by questionnaire coverage and event",
        "bootstrap_draws": BOOTSTRAPS,
        "diagnostics": diagnostics,
        "metrics": {key: {label: describe(points[:, j], draws[:, :, j], days, raw[:, j])
                          for label, (points, draws, raw) in fits.items()}
                    for j, key in enumerate(keys)},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
