"""Validate the household-level SB X-learner on later events and held-out households."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_duration_tlearner import used_calendar_slots
from evaluate_ukds_sb_uplift import BOOST, DIRECTION, GRID, INNER_FOLDS, OUTCOMES, OUTER_FOLDS, historical_load, learn, validation


KINDS = ("sb_high", "sb_low")
CUTOFF = "2013-08-01"
X = "x_learner"
HISTORY = "historical_window_load"


def split_calendar(events, cutoff):
    sb = [i for i, event in enumerate(events) if event[0]["kind"] in KINDS]
    early = [i for i in sb if events[i][0]["day"] < cutoff]
    late = [i for i in sb if events[i][0]["day"] >= cutoff]
    if not early or not late:
        raise ValueError("Both calendar periods must contain SB events")
    slots = {i: used_calendar_slots(events[i]) for i in sb}
    reserved = set().union(*(slots[i] for i in late))
    cutoff_utc = pd.Timestamp(cutoff, tz="Europe/London").tz_convert("UTC").tz_localize(None).to_datetime64()
    train = [i for i in early if max(slots[i]) < cutoff_utc and not slots[i] & reserved]
    dropped = [i for i in early if i not in train]
    if any({events[i][0]["kind"] for i in selection} != set(KINDS) for selection in (train, late)):
        raise ValueError("Both calendar periods must contain both SB signal types")
    return train, late, dropped


def average_by_kind(values, kinds):
    return np.column_stack([values[:, kinds == kind].mean(axis=1) for kind in KINDS])


def ranks_in_fold(values, tie):
    order = np.lexsort((np.broadcast_to(tie[:, None], values.shape), values), axis=0)
    return (np.argsort(order, axis=0) + .5) / len(values)


def evaluate_folds(x, d, y, late_y, early_load, late_load):
    scores_early = np.full_like(y, np.nan)
    scores_late = np.full_like(late_y, np.nan)
    prediction = np.full_like(y, np.nan)
    ties = np.random.default_rng(SEED).permutation(len(d))
    ranks = {period: {name: np.full_like(y, np.nan) for name in (X, HISTORY)} for period in ("early", "late")}
    folds = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for i, (train, test) in enumerate(folds.split(x, d), start=1):
        train_x, test_x = x.iloc[train], x.iloc[test]
        early_fit = nuisance(train_x, y[train], d[train], test_x)
        scores_early[test] = dr_scores(y[test], d[test], early_fit)
        prediction[test] = learn(train_x, y[train], d[train], test_x, early_fit[2], x_only=True)[X]
        # Late outcomes only estimate the common held-out AIPW scores for evaluation.
        late_fit = nuisance(train_x, late_y[train], d[train], test_x)
        np.testing.assert_array_equal(late_fit[2], early_fit[2])
        scores_late[test] = dr_scores(late_y[test], d[test], late_fit)
        for period, baseline in (("early", early_load), ("late", late_load)):
            ranks[period][X][test] = ranks_in_fold(prediction[test] * DIRECTION, ties[test])
            load = np.where(np.isfinite(baseline[test]), baseline[test], np.nanmedian(baseline[train], axis=0))
            ranks[period][HISTORY][test] = ranks_in_fold(load, ties[test])
        print(f"Completed household fold {i}/{OUTER_FOLDS}", file=sys.stderr, flush=True)
    for values in (scores_early, scores_late, prediction, *ranks["early"].values(), *ranks["late"].values()):
        if not np.isfinite(values).all():
            raise ValueError("Incomplete held-out scores or rankings")
    np.testing.assert_array_equal(ranks["early"][X], ranks["late"][X])
    return scores_early, scores_late, ranks, prediction, ties


def leave_one_month(scores, kinds, months, ranks, ties):
    result = {}
    counts = np.rint(len(scores) * GRID).astype(int)
    for j, (kind, outcome) in enumerate(zip(KINDS, OUTCOMES, strict=True)):
        order = np.lexsort((ties, -ranks[X][:, j]))
        top = np.array_split(order, 4)[0]
        rows = {}
        for month in sorted(set(months[kinds == kind])):
            mask = (kinds == kind) & (months != month)
            benefit = scores[:, mask].mean(axis=1) * DIRECTION[j]
            overall = benefit.mean()
            qini = np.zeros(len(GRID))
            qini[1:-1] = [count / len(benefit) * (benefit[order[:count]].mean() - overall) for count in counts[1:-1]]
            rows[month] = {"events_kept": int(mask.sum()), "top_minus_random": float(benefit[top].mean() - overall),
                           "qini_area": float(trapezoid(qini, GRID))}
        result[outcome] = rows
    return result


def event_summary(events, indices):
    selected = [events[i][0] for i in indices]
    return {"counts": dict(Counter(meta["kind"] for meta in selected)),
            "days": {kind: sorted(meta["day"] for meta in selected if meta["kind"] == kind) for kind in KINDS}}


def evaluate(project, cutoff):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/sb-uplift-causal-forest.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    train, test, dropped = split_calendar(events, cutoff)
    print(f"Training events: {event_summary(events, train)['counts']}; test events: {event_summary(events, test)['counts']}",
          file=sys.stderr, flush=True)
    readings = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(readings, events))
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    if counts != reference["households"] or history != reference["features"]:
        raise ValueError("Unexpected household or feature coverage")

    deltas = np.column_stack([delta[0] for _, delta in iter_event_outcomes(readings.loc[:, frame.index], events)])
    kinds = np.array([event[0]["kind"] for event in events])
    months = np.array([event[0]["day"][:7] for event in events])
    early_load, late_load = (historical_load(frame, [events[i] for i in selected]) for selected in (train, test))
    early_scores, late_scores, ranks, predictions, ties = evaluate_folds(
        frame[history], d, average_by_kind(deltas[:, train], kinds[train]), deltas[:, test], early_load, late_load)
    early = validation(early_scores, ranks["early"], {X: predictions}, d, ties)
    late = validation(average_by_kind(late_scores, kinds[test]), ranks["late"], {X: predictions}, d, ties)
    return {"cutoff_local": cutoff, "households": counts, "features": history, "model": BOOST, "seed": SEED,
            "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
            "interval_method": "Paired household bootstrap with fixed out-of-fold rankings and AIPW scores; conditional on the calendar",
            "calendar": {"early": event_summary(events, train), "late": event_summary(events, test),
                         "purged": event_summary(events, dropped)},
            "early": early, "late": late,
            "late_leave_one_month_out": leave_one_month(late_scores, kinds[test], months[test], ranks["late"], ties)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cutoff", default=CUTOFF)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project, args.cutoff), indent=2, allow_nan=False))
