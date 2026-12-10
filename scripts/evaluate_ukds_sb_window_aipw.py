"""Estimate SB tariff responses by signal duration using the updated propensity models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, PROPENSITY_FLOOR, SEED, START, estimating_terms,
    feature_sets, interval, match, measure, nuisance_predictions, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import propensity_diagnostics
from evaluate_ukds_event_survey_flag import flag_predictions
from evaluate_ukds_event_tlearner import iter_event_outcomes
from evaluate_ukds_event_xgb_propensity import boosted_propensity
from evaluate_ukds_load_did import london_start
from evaluate_ukds_sb_duration_tlearner import TAGS


def aipw_scores(y, treated, fit):
    base, correction, _, _ = estimating_terms(y, treated, *fit, PROPENSITY_FLOOR)
    return base + correction


def bootstrap(scores, treated):
    control, dynamic = np.flatnonzero(~treated), np.flatnonzero(treated)
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, *scores.shape[1:]))
    for i in range(BOOTSTRAPS):
        co = rng.choice(control, len(control), replace=True)
        tr = rng.choice(dynamic, len(dynamic), replace=True)
        draws[i] = scores[np.r_[co, tr]].mean(axis=0)
    return draws


def event_metadata(meta, signal):
    start = london_start(signal)[0]
    return {"day": meta["day"], "start_local": start.isoformat(), "start_hour": start.hour + start.minute / 60,
            "weekday": start.dayofweek < 5, "month": start.month}


def compare_arms(prefix, event_rows, scores, treated):
    tags = [f"{prefix}{hours}" for hours in (3, 6, 12)]
    arm_labels, contexts, blocks = [], [], []
    for arm, tag in enumerate(tags):
        blocks.append(scores[tag] / int(tag[1:]))
        for event in event_rows[tag]:
            arm_labels.append(arm)
            contexts.append((event["start_hour"], event["weekday"]))
    cells = sorted(set(contexts))
    arm = np.asarray(arm_labels)
    context = np.asarray([cells.index(cell) for cell in contexts])
    table = np.zeros((len(cells), len(tags)), dtype=int)
    np.add.at(table, (context, arm), 1)
    common = (table > 0).all(axis=1)
    keep = common[context]
    arm, context = arm[keep], context[keep]
    # One row per event. Columns retain household-level AIPW scores for paired inference.
    response = np.concatenate(blocks, axis=1).T[keep]
    propensity = table[context] / table[context].sum(axis=1, keepdims=True)

    ipw, augmented = [], []
    for j in range(len(tags)):
        observed = arm == j
        model = {k: response[(context == k) & observed].mean(axis=0) for k in np.unique(context)}
        predicted = np.stack([model[k] for k in context])
        weight = observed[:, None] / propensity[:, j, None]
        ipw.append((weight * response).mean(axis=0))
        augmented.append((predicted + weight * (response - predicted)).mean(axis=0))
    augmented = np.stack(augmented, axis=1)
    np.testing.assert_allclose(ipw, augmented.T, atol=1e-10)
    points, draws = augmented.mean(axis=0), bootstrap(augmented, treated)
    return {
        "events_on_common_support": int(keep.sum()),
        "common_support": [{"start_hour": hour, "weekday": weekday, "events_by_duration": dict(zip(tags, table[k].tolist()))}
                           for k, (hour, weekday) in enumerate(cells) if common[k]],
        "kwh_per_hour": {tag: interval(points[j], draws[:, j]) for j, tag in enumerate(tags)},
        "kwh_per_hour_change_vs_3h": {
            tag: interval(points[j] - points[0], draws[:, j] - draws[:, 0]) for j, tag in enumerate(tags)
        },
        "method": "event-level IPW and AIPW with saturated start-hour and weekday-by-duration cells",
    }


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    durations = json.loads((output / "sb-duration-tlearner.json").read_text())
    flag_reference = json.loads((output / "event-survey-flag-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    treated = frame.index.str.startswith("D")
    households = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if households != prior["households"]:
        raise ValueError("Unexpected change to the event analysis sample")

    responses = {tag: [] for tag in TAGS}
    event_rows = {tag: [] for tag in TAGS}
    for (_, windows, _), (meta, delta) in zip(events, iter_event_outcomes(readings.loc[:, frame.index], events), strict=True):
        tag = meta["tag"]
        if tag in responses:
            if len(windows[0]) / 2 != int(tag[1:]):
                raise ValueError("Signal duration differs from its tag")
            responses[tag].append(delta[0])
            event_rows[tag].append(event_metadata(meta, windows[0]))
    y = np.column_stack([np.mean(responses[tag], axis=0) for tag in TAGS])
    raw = y[treated].mean(axis=0) - y[~treated].mean(axis=0)
    np.testing.assert_allclose(raw, [durations["strata"][tag]["observed_difference_kwh"]["signal_kwh"]
                                     for tag in TAGS], atol=1e-10)

    answered = frame[selected["survey"]].notna().any(axis=1).to_numpy()
    x = frame[selected["history"]].assign(has_selected_survey_response=answered.astype(int))
    flag_fit = flag_predictions(answered, y, treated)
    m0, m1, _ = nuisance_predictions(x, y, treated)
    fits = {"flag_only": flag_fit, "flag_and_history": (m0, m1, boosted_propensity(x, treated))}
    scores = np.stack([aipw_scores(y, treated, fit) for fit in fits.values()], axis=1)
    point = scores.mean(axis=0)
    draws = bootstrap(scores, treated)
    flag_events, flag_scores = {}, {}
    for i, tag in enumerate(TAGS):
        target = np.column_stack(responses[tag])
        flag_scores[tag] = aipw_scores(target, treated, flag_predictions(answered, target, treated))
        event_scores = flag_scores[tag].mean(axis=0)
        np.testing.assert_allclose(event_scores.mean(), point[0, i], atol=1e-10)
        flag_events[tag] = event_scores
    for prefix, outcome in (("H", "sb_high_signal_kwh"), ("L", "sb_low_signal_kwh")):
        mean = np.concatenate([flag_events[tag] for tag in TAGS if tag.startswith(prefix)]).mean()
        np.testing.assert_allclose(mean, flag_reference["outcomes"][outcome]["aipw"]["flag_only"]["estimate"], atol=1e-10)

    strata = {}
    for i, tag in enumerate(TAGS):
        hours = int(tag[1:])
        reference = TAGS.index(f"{tag[0]}3")
        loo = (flag_events[tag].sum() - flag_events[tag]) / (len(flag_events[tag]) - 1)
        strata[tag] = {
            "events": len(event_rows[tag]), "hours": hours, "calendar": event_rows[tag],
            "raw_kwh": float(raw[i]), "flag_leave_one_event_out_kwh": [float(loo.min()), float(loo.max())],
            "models": {name: {
                "kwh_per_window": interval(point[m, i], draws[:, m, i]),
                "kwh_per_hour": interval(point[m, i] / hours, draws[:, m, i] / hours),
                "kwh_per_hour_change_vs_3h": interval(
                    point[m, i] / hours - point[m, reference] / 3,
                    draws[:, m, i] / hours - draws[:, m, reference] / 3,
                ),
            } for m, name in enumerate(fits)},
        }
    return {
        "households": households, "bootstrap_draws": BOOTSTRAPS, "propensity_floor": PROPENSITY_FLOOR,
        "diagnostics": {name: propensity_diagnostics(fit[2], treated) for name, fit in fits.items()},
        "strata": strata,
        "multiarm_event_comparison": {
            prefix: compare_arms(prefix, event_rows, flag_scores, treated) for prefix in ("H", "L")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
