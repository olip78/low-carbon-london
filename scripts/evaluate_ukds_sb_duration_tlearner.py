"""Fit separate SB event T-learners for each price direction and window duration."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate_ukds_event_tlearner import (
    END, HALF_HOUR, SEED, START, crossfit_tlearner, feature_sets, fit_xgb,
    iter_event_outcomes, match, measure, outcomes, read_calendar,
)

TAGS = ("H3", "H6", "H12", "L3", "L6", "L12", "L24")
TARGETS = ["signal_kwh", "before_kwh", "after_kwh"]


def used_calendar_slots(event):
    _, windows, references = event
    return set(np.concatenate([piece for windows_in_day in (windows, *references) for piece in windows_in_day]))


def heldout(frame, columns, d, events, household_split):
    if len(events) < 4:
        return {"available": False, "reason": "Fewer than four events in this duration stratum"}
    pivot = len(events) - max(2, len(events) // 3)
    validation = events[pivot:]
    validation_slots = set().union(*(entry[2] for entry in validation))
    training = [entry for entry in events[:pivot] if not entry[2] & validation_slots]
    if len(training) < 2:
        return {"available": False, "reason": "Fewer than two training events after removing overlapping slots"}
    train_homes, test_homes = household_split
    train_y = np.mean([entry[1][0] for entry in training], axis=0)
    test_y = np.mean([entry[1][0] for entry in validation], axis=0)
    scores = {}
    predicted = []
    for name, mask in (("control", ~d), ("dynamic", d)):
        train = train_homes[mask[train_homes]]
        test = test_homes[mask[test_homes]]
        model = fit_xgb(frame[columns].iloc[train], train_y[train], ())
        prediction = model.predict(frame[columns].iloc[test_homes])
        predicted.append(prediction)
        error = test_y[test] - prediction[mask[test_homes]]
        baseline = test_y[test] - train_y[train].mean()
        scores[name] = {"xgboost_rmse_kwh": float(np.sqrt(np.mean(error**2))),
                        "group_mean_rmse_kwh": float(np.sqrt(np.mean(baseline**2)))}
    return {
        "available": True,
        "training_days": [row[0]["day"] for row in training],
        "test_days": [row[0]["day"] for row in validation],
        "factual_prediction": scores,
        "test_att_prediction_kwh": float((predicted[1] - predicted[0])[d[test_homes]].mean()),
        "test_observed_difference_kwh": float(test_y[test_homes[d[test_homes]]].mean()
                                             - test_y[test_homes[~d[test_homes]]].mean()),
    }


def evaluate(project, prior):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    energy = measure(project, dates, events)
    common = outcomes(energy, events).dropna()
    frame, sets = feature_sets(project / "data/processed/ukds-7857", common)
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if counts != prior["households"]:
        raise ValueError("Unexpected change to the household sample")
    split = train_test_split(np.arange(len(frame)), test_size=.5, stratify=treated, random_state=SEED)
    subsets = {tag: [] for tag in TAGS}
    for event, (meta, delta) in zip(events, iter_event_outcomes(energy.loc[:, frame.index], events), strict=True):
        if meta["tag"] in subsets:
            subsets[meta["tag"]].append((meta, delta, used_calendar_slots(event)))

    strata = {}
    for tag, subset in subsets.items():
        subset.sort(key=lambda entry: entry[0]["day"])
        values = np.mean([entry[1] for entry in subset], axis=0).T
        for index, name in enumerate(TARGETS):
            frame[name] = values[:, index]
        raw = values[treated].mean(axis=0) - values[~treated].mean(axis=0)
        models = {
            name: crossfit_tlearner(frame, columns, TARGETS if name == "history" else TARGETS[:1], treated)
            for name, columns in sets.items()
        }
        history = models["history"]
        history["net_kwh"] = {key: sum(history[window][key] for window in TARGETS) for key in ("ate", "att")}
        strata[tag] = {
            "hours": int(tag[1:]), "events": len(subset), "days": [entry[0]["day"] for entry in subset],
            "observed_difference_kwh": {**dict(zip(TARGETS, raw.tolist())), "net_kwh": float(raw.sum())},
            "models": models,
            "heldout_events_history": heldout(frame, sets["history"], treated, subset, split),
        }

    for prefix, kind in (("H", "sb_high"), ("L", "sb_low")):
        selected = [strata[tag] for tag in TAGS if tag.startswith(prefix)]
        weighted = np.average([row["observed_difference_kwh"]["signal_kwh"] for row in selected],
                              weights=[row["events"] for row in selected])
        np.testing.assert_allclose(weighted, prior["observed_difference"][f"{kind}_signal_kwh"], atol=1e-12)
    return {"households": counts, "features": sets, "strata": strata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    prior = json.loads((args.project / "output/eda/event-tlearner.json").read_text())
    print(json.dumps(evaluate(args.project, prior), indent=2, allow_nan=False))
