"""Cross-fit household uplift models for CM and check transfer to the autumn events."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance, prepare
from evaluate_ukds_sb_duration_tlearner import used_calendar_slots
from evaluate_ukds_sb_rlearner import expand
from evaluate_ukds_sb_temporal_uplift import ranks_in_fold
from evaluate_ukds_sb_uplift import BOOST, FOREST, GRID, INNER_FOLDS, OUTER_FOLDS, learn, validation


OUTCOMES = ("cm_signal_kwh", "cm_share_pp")
DIRECTION = np.array([-1, -1])
MODEL = "x_learner"
FOREST_MODEL = "causal_forest"
EVENT_MODEL = "x_event"
WINDOW_FEATURES = ("high_hours", "low_before_hours", "low_after_hours")
CUTOFF = "2013-10-01"


def event_blocks(slots):
    blocks = []
    for i, window in enumerate(slots):
        joined = [positions for positions, used in blocks if used & window]
        retained = [(positions, used) for positions, used in blocks if not used & window]
        joined_positions = set().union({i}, *joined)
        merged = set().union(*(slots[j] for j in joined_positions))
        blocks = [*retained, (joined_positions, merged)]
    return sorted(sorted(positions) for positions, _ in blocks)


def predict_events(x, y, d, train_events, query_x, query_events, propensity):
    n_homes, n_train_events, n_outcomes = y.shape
    imputed = np.empty_like(y)
    folds = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    for train, valid in folds.split(x, d):
        m0, m1, _ = nuisance(x.iloc[train], y[train].reshape(len(train), -1), d[train], x.iloc[valid])
        flat, dynamic = (m.reshape(len(valid), n_train_events, n_outcomes) for m in (m0, m1))
        imputed[valid] = np.where(d[valid, None, None], y[valid] - flat, dynamic - y[valid])
    if len(x) != n_homes or len(train_events) != n_train_events:
        raise ValueError("Inconsistent event-level training dimensions")

    transform = prepare(x)
    training = transform.fit_transform(x)
    query = expand(transform.transform(query_x), query_events)
    effect = np.zeros((len(query_x), len(query_events), n_outcomes))
    for group, weight in ((~d, propensity), (d, 1 - propensity)):
        features = expand(training[group], train_events)
        weights = np.full(len(features), 1 / n_train_events)
        for j in range(n_outcomes):
            target = imputed[group, :, j].ravel()
            model = XGBRegressor(**BOOST).fit(features, target, sample_weight=weights)
            effect[:, :, j] += weight[:, None] * model.predict(query).reshape(len(query_x), len(query_events))
    return effect


def cross_fit(x, d, responses, early, late, causal_forest, event_features=None):
    all_y = responses.mean(axis=1)
    early_y = responses[:, early].mean(axis=1)
    event_scores = np.full_like(responses, np.nan)
    scores = {"full": np.full_like(all_y, np.nan), "early": np.full_like(early_y, np.nan)}
    names = (MODEL, FOREST_MODEL) if causal_forest else (MODEL,)
    if event_features is not None:
        names = (*names, EVENT_MODEL)
    predictions = {period: {name: np.full_like(all_y, np.nan) for name in names}
                   for period in ("full", "early", "late")}
    ranks = {period: {name: np.full_like(all_y, np.nan) for name in names} for period in predictions}
    tie = np.random.default_rng(SEED).permutation(len(d))
    folds = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for i, (train, test) in enumerate(folds.split(x, d), start=1):
        train_x, test_x = x.iloc[train], x.iloc[test]
        for period, y in (("full", all_y), ("early", early_y)):
            fit = nuisance(train_x, y[train], d[train], test_x)
            scores[period][test] = dr_scores(y[test], d[test], fit)
            fold_predictions = learn(train_x, y[train], d[train], test_x, fit[2], causal_forest, x_only=True)
            for name, predicted in fold_predictions.items():
                predictions[period][name][test] = predicted
                ranks[period][name][test] = ranks_in_fold(predicted * DIRECTION, tie[test])
            if period == "early":
                for name, predicted in fold_predictions.items():
                    predictions["late"][name][test] = predicted
                    ranks["late"][name][test] = ranks["early"][name][test]
            if event_features is not None:
                training_events = np.arange(len(event_features)) if period == "full" else early
                effects = predict_events(train_x, responses[train][:, training_events], d[train],
                                         event_features[training_events], test_x, event_features, fit[2])
                selected = (("full", training_events),) if period == "full" else (("early", early), ("late", late))
                for label, positions in selected:
                    predicted = effects[:, positions].mean(axis=1)
                    predictions[label][EVENT_MODEL][test] = predicted
                    ranks[label][EVENT_MODEL][test] = ranks_in_fold(predicted * DIRECTION, tie[test])
        # These models only score the held-out outcomes. They never enter either ranking.
        y_events = responses.reshape(len(d), -1)
        fit = nuisance(train_x, y_events[train], d[train], test_x)
        event_scores[test] = dr_scores(y_events[test], d[test], fit).reshape(-1, responses.shape[1], len(OUTCOMES))
        print(f"Completed household fold {i}/{OUTER_FOLDS}", file=sys.stderr, flush=True)

    for name, positions in (("full", np.arange(responses.shape[1])), ("early", early)):
        np.testing.assert_allclose(scores[name], event_scores[:, positions].mean(axis=1), atol=1e-8)
    arrays = [value for result in (predictions, ranks) for models in result.values() for value in models.values()]
    if not all(np.isfinite(value).all() for value in (event_scores, *arrays)):
        raise ValueError("Incomplete held-out rankings or scores")
    return event_scores, predictions, ranks, tie


def sensitivity(scores, ranks, tie, blocks, days):
    result = {}
    counts = np.rint(len(scores) * GRID).astype(int)
    for j, outcome in enumerate(OUTCOMES):
        order = np.lexsort((tie, -ranks[:, j]))
        top = np.array_split(order, 4)[0]
        per_block = []
        for block in blocks:
            keep = np.ones(scores.shape[1], dtype=bool)
            keep[block] = False
            benefit = scores[:, keep, j].mean(axis=1) * DIRECTION[j]
            baseline = benefit.mean()
            qini = np.zeros(len(GRID))
            qini[1:-1] = [count / len(benefit) * (benefit[order[:count]].mean() - baseline) for count in counts[1:-1]]
            per_block.append({"omitted_days": [days[i] for i in block], "events_kept": int(keep.sum()),
                              "top_minus_random": float(benefit[top].mean() - baseline),
                              "qini_area": float(trapezoid(qini, GRID))})
        result[outcome] = per_block
    return result


def evaluate(project, causal_forest=False, event_model=False):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/sb-uplift-causal-forest.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Event calendar differs from previous runs")
    cm = sorted((event for event in events if event[0]["kind"] == "cm"), key=lambda event: event[0]["day"])
    slots = [used_calendar_slots(event) for event in cm]
    days = [event[0]["day"] for event in cm]
    late = np.array([i for i, day in enumerate(days) if day >= CUTOFF])
    late_slots = set().union(*(slots[i] for i in late))
    cutoff = pd.Timestamp(CUTOFF, tz="Europe/London").tz_convert("UTC").tz_localize(None).to_datetime64()
    early = np.array([i for i, day in enumerate(days)
                      if day < CUTOFF and max(slots[i]) < cutoff and not slots[i] & late_slots])
    if len(cm) != 13 or len(early) < 2 or len(late) < 2:
        raise ValueError("Unexpected CM calendar coverage")
    blocks = event_blocks([slots[i] for i in late])
    if len(blocks) < 2:
        raise ValueError("Leave-block-out sensitivity requires two disjoint test blocks")

    readings = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(readings, events))
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    if counts != reference["households"] or history != reference["features"]:
        raise ValueError("Household sample or feature set differs from SB")
    event_position = {day: i for i, day in enumerate(days)}
    responses = np.full((len(frame), len(cm), len(OUTCOMES)), np.nan)
    for meta, delta in iter_event_outcomes(readings.loc[:, frame.index], events):
        if meta["kind"] == "cm":
            responses[:, event_position[meta["day"]]] = delta[[0, 3]].T
    np.testing.assert_allclose(responses.mean(axis=1), frame[list(OUTCOMES)].to_numpy(), atol=1e-10)
    features = np.asarray([event[0]["window_hours"] for event in cm]) if event_model else None
    event_scores, predictions, ranks, tie = cross_fit(frame[history], d, responses, early, late, causal_forest, features)
    results = {}
    periods = (("full", np.arange(len(cm))), ("early", early), ("late", late))
    for period, positions in periods:
        results[period] = validation(event_scores[:, positions].mean(axis=1), ranks[period],
                                     predictions[period], d, tie,
                                     outcome_names=OUTCOMES, direction=DIRECTION,
                                     paired_models=((EVENT_MODEL, MODEL),) if event_model else ())
    late_days = [days[i] for i in late]
    forest_analysis = {}
    if causal_forest:
        forest_analysis = {"forest": FOREST,
                           "forest_late_leave_one_block_out": sensitivity(
                               event_scores[:, late], ranks["early"][FOREST_MODEL], tie, blocks, late_days)}
    event_analysis = {}
    if event_model:
        early_profiles = {tuple(features[i]) for i in early}
        event_analysis = {
            "event_features": WINDOW_FEATURES,
            "late_window_profiles_seen_early": [days[i] for i in late if tuple(features[i]) in early_profiles],
            "event_model_late_leave_one_block_out": sensitivity(
                event_scores[:, late], ranks["late"][EVENT_MODEL], tie, blocks, late_days),
        }
    return {"households": counts, "features": history, "model": BOOST, "seed": SEED, **forest_analysis, **event_analysis,
            "outcome_units": {"cm_signal_kwh": "kWh", "cm_share_pp": "percentage points"},
            "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
            "interval_method": "Household bootstrap, pointwise and conditional on fixed rankings, scores and events",
            "calendar": {"cutoff_local": CUTOFF, "full_events": [event[0] for event in cm],
                         "early_days": [days[i] for i in early], "late_days": late_days,
                         "purged_days": [day for day in days if day < CUTOFF and day not in [days[i] for i in early]],
                         "late_blocks": [[late_days[i] for i in block] for block in blocks]},
            "results": results,
            "late_leave_one_block_out": sensitivity(event_scores[:, late], ranks["early"][MODEL], tie, blocks, late_days)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--causal-forest", action="store_true", help="Include the household-level EconML causal forest")
    parser.add_argument("--event-model", action="store_true", help="Include an event-level X-learner with window lengths")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project, args.causal_forest, args.event_model), indent=2, allow_nan=False))
