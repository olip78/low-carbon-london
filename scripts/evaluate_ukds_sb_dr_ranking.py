"""Validate DR-learner effect rankings across held-out households and SB events."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate_ukds_event_tlearner import (
    END, HALF_HOUR, SEED, START, feature_sets, fit_xgb, iter_event_outcomes,
    match, measure, outcomes, read_calendar,
)
from evaluate_ukds_sb_duration_tlearner import TAGS, used_calendar_slots
from evaluate_ukds_sb_x_dr_learner import BOOTSTRAPS, interval, outcome_models, propensity_model, pseudo_outcomes


def rank_groups(prediction, score, treated, direction, seed=SEED):
    order = np.argsort(direction * prediction, kind="stable")
    weak, mid, strong = np.array_split(order, 3)
    groups = {}
    for name, members in (("weak", weak), ("middle", mid), ("strong", strong)):
        groups[name] = {
            "households": int(len(members)), "dynamic": int(treated[members].sum()),
            "predicted_kwh": float(prediction[members].mean()),
            "aipw_kwh": float(score[members].mean()),
        }
    # Positive oriented gap means that the ranking found a larger response in the expected direction.
    a, b = direction * score[strong], direction * score[weak]
    rng = np.random.default_rng(seed)
    bootstrap = np.array([
        rng.choice(a, len(a), replace=True).mean() - rng.choice(b, len(b), replace=True).mean()
        for _ in range(BOOTSTRAPS)
    ])
    return {"groups": groups, "oriented_strong_minus_weak_kwh": interval(a.mean() - b.mean(), bootstrap)}


def assess(x, d, train_homes, test_homes, train_events, test_events, direction):
    y_train = np.mean([row[1] for row in train_events], axis=0)
    y_test = np.mean([row[1] for row in test_events], axis=0)
    x_train, x_test = x.iloc[train_homes], x.iloc[test_homes]
    y_train, d_train = y_train[train_homes], d[train_homes]
    y_test, d_test = y_test[test_homes], d[test_homes]

    control, dynamic = outcome_models(x_train, y_train, d_train)
    effect = fit_xgb(x_train, pseudo_outcomes(x_train, y_train, d_train), ())
    e = propensity_model(x_train, d_train).predict_proba(x_test)[:, 1]
    supported = (e >= .05) & (e <= .95)
    x_test, y_test, d_test, e = x_test.iloc[supported], y_test[supported], d_test[supported], e[supported]
    m0, m1 = control.predict(x_test), dynamic.predict(x_test)
    score = m1 - m0 + d_test * (y_test - m1) / e - (~d_test) * (y_test - m0) / (1 - e)

    return {
        "train_dates": [row[0]["day"] for row in train_events],
        "test_dates": [row[0]["day"] for row in test_events],
        "test_households": int(len(score)), "test_dynamic": int(d_test.sum()),
        "excluded_outside_overlap": int((~supported).sum()),
        "DR-learner": rank_groups(effect.predict(x_test), score, d_test, direction),
        "T-learner": rank_groups(m1 - m0, score, d_test, direction),
    }


def evaluate(project, prior, expected):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    energy = measure(project, dates, events)
    common = outcomes(energy, events).dropna()
    frame, sets = feature_sets(project / "data/processed/ukds-7857", common)
    x = frame[sets["history"]]
    d = frame.index.str.startswith("D")
    if len(frame) != sum(expected["households"].values()) or d.sum() != expected["households"]["dynamic"]:
        raise ValueError("Unexpected change to the household sample")
    household_train, household_test = train_test_split(
        np.arange(len(frame)), test_size=.5, stratify=d, random_state=SEED
    )
    by_tag = {tag: [] for tag in TAGS}
    for event, (meta, delta) in zip(events, iter_event_outcomes(energy.loc[:, frame.index], events), strict=True):
        if meta["tag"] in by_tag:
            by_tag[meta["tag"]].append((meta, delta[0], used_calendar_slots(event)))

    strata = {}
    for tag, rows in by_tag.items():
        rows.sort(key=lambda row: row[0]["day"])
        direction = -1 if tag.startswith("H") else 1
        row = strata[tag] = {
            "events": len(rows),
            "heldout_households": assess(x, d, household_train, household_test, rows, rows, direction),
        }
        split = expected["strata"][tag]["heldout_events_history"]
        if split["available"]:
            training = [item for item in rows if item[0]["day"] in split["training_days"]]
            test = [item for item in rows if item[0]["day"] in split["test_days"]]
            if set.union(*(event[2] for event in training)) & set.union(*(event[2] for event in test)):
                raise ValueError("Held-out event and training use overlapping slots")
            row["heldout_households_and_events"] = assess(
                x, d, household_train, household_test, training, test, direction
            )
    return {"households": expected["households"], "seed": SEED, "bootstrap_draws": BOOTSTRAPS,
            "overlap_bounds": [.05, .95], "features": sets["history"], "strata": strata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    outputs = args.project / "output/eda"
    prior = json.loads((outputs / "event-tlearner.json").read_text())
    expected = json.loads((outputs / "sb-duration-tlearner.json").read_text())
    print(json.dumps(evaluate(args.project, prior, expected), indent=2, allow_nan=False))
