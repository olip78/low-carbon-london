"""Predict event-level SB responses in the dynamic-tariff group."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, SEED, START, feature_sets, match, measure, outcomes, read_calendar
from evaluate_ukds_event_tlearner import iter_event_outcomes
from evaluate_ukds_load_did import london_start
from evaluate_ukds_sb_duration_tlearner import used_calendar_slots
from evaluate_ukds_xgb_flexibility import fit_xgb


KINDS = ("sb_high", "sb_low")
HOLIDAYS = set(pd.to_datetime([
    "2013-01-01", "2013-03-29", "2013-04-01", "2013-05-06", "2013-05-27",
    "2013-08-26", "2013-12-25", "2013-12-26",
]))


def event_record(meta, event):
    _, windows, _ = event
    start = london_start(windows[0])[0]
    angle = 2 * np.pi * (start.hour + start.minute / 60) / 24
    holiday = start.normalize() in HOLIDAYS
    attributes = {
        "signal_hours": meta["window_hours"][0], "start_hour": start.hour + start.minute / 60,
        "start_hour_sin": float(np.sin(angle)), "start_hour_cos": float(np.cos(angle)),
        "starts_on_weekend": int(start.dayofweek >= 5 and not holiday), "starts_on_bank_holiday": int(holiday),
    }
    return {"start_local": start.isoformat(), "event_day": meta["day"],
            "attributes": attributes, "slots": used_calendar_slots(event)}


def model_scores(y, predicted):
    valid = np.isfinite(predicted)
    error = y[valid] - predicted[valid]
    return {"rmse_kwh": float(np.sqrt(np.mean(error**2))), "mae_kwh": float(np.abs(error).mean()),
            "r2": r2_score(y[valid], predicted[valid]), "pairs": int(valid.sum())}


def cross_validate(records, response, homes_x, mode):
    n_events, n_homes = response.shape
    event_frame = pd.DataFrame([row["attributes"] for row in records])
    event_index = np.repeat(np.arange(n_events), n_homes)
    home_index = np.tile(np.arange(n_homes), n_events)
    event_x = event_frame.iloc[event_index].reset_index(drop=True)
    full_x = pd.concat((event_x, homes_x.iloc[home_index].reset_index(drop=True)), axis=1)
    y = response.reshape(-1)
    columns = {"train_mean": np.full(len(y), np.nan), "event_features": np.full(len(y), np.nan),
               "event_and_household_features": np.full(len(y), np.nan)}
    if mode == "new_households":
        columns["known_event_mean"] = np.full(len(y), np.nan)
        split = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(homes_x)
        split_axis = home_index
    else:
        split = KFold(n_splits=N_FOLDS).split(records)
        split_axis = event_index

    folds = []
    for training, validation in split:
        initial_train_size = len(training)
        if mode == "new_events":
            forbidden = set().union(*(records[i]["slots"] for i in validation))
            training = np.asarray([i for i in training if not records[i]["slots"] & forbidden])
            if not len(training):
                raise ValueError("No training events after purging overlapping readings")
        train, test = np.isin(split_axis, training), np.isin(split_axis, validation)
        folds.append({"training_units": len(training), "test_units": len(validation),
                      "purged_training_events": initial_train_size - len(training)})
        columns["train_mean"][test] = y[train].mean()
        if mode == "new_households":
            columns["known_event_mean"][test] = response[:, training].mean(axis=1)[event_index[test]]
        for name, x in (("event_features", event_x), ("event_and_household_features", full_x)):
            model = fit_xgb(x.loc[train], y[train], ())
            columns[name][test] = model.predict(x.loc[test])

    if any(not np.isfinite(values).all() for values in columns.values()):
        raise ValueError("Missing out-of-fold predictions")
    return {"folds": folds, "scores": {name: model_scores(y, values) for name, values in columns.items()}}


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    cumulative = json.loads((output / "sb-household-totals.json").read_text())["signals"]
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    common = outcomes(readings, events).dropna()
    common = common.loc[common.index.str.startswith("D")]
    if len(common) != prior["households"]["dynamic"]:
        raise ValueError("Unexpected change to the dynamic-tariff sample")
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857", common)
    homes_x = frame[selected["history_and_survey"]]
    records, responses = ({kind: [] for kind in KINDS} for _ in range(2))
    for event, (meta, delta) in zip(events, iter_event_outcomes(readings.loc[:, frame.index], events), strict=True):
        kind = meta["kind"]
        if kind in records:
            records[kind].append(event_record(meta, event))
            responses[kind].append(delta[0])
    results = {}
    for kind in KINDS:
        order = np.argsort([row["start_local"] for row in records[kind]])
        calendar = [records[kind][i] for i in order]
        response = np.asarray(responses[kind])[order]
        if len(response) != cumulative[kind]["events"]:
            raise ValueError("Unexpected change to the number of SB events")
        np.testing.assert_allclose(response.sum(axis=0).mean(), cumulative[kind]["groups"]["dynamic"]["mean_kwh"],
                                   atol=1e-10)
        results[kind] = {"events": len(calendar),
                         "bank_holiday_starts": sum(row["attributes"]["starts_on_bank_holiday"] for row in calendar),
                         "new_households": cross_validate(calendar, response, homes_x, "new_households"),
                         "new_events": cross_validate(calendar, response, homes_x, "new_events")}
    return {"dynamic_households": len(frame), "household_features": homes_x.columns.tolist(),
            "event_features": list(calendar[0]["attributes"]), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
