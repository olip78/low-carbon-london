"""Cross-validate household predictions of cumulative SB high and low responses."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, SEED, START, feature_sets, match, measure, outcomes, read_calendar
from evaluate_ukds_xgb_flexibility import fit_xgb


TARGETS = {"sb_high": "sb_high_signal_kwh", "sb_low": "sb_low_signal_kwh"}
REPEAT_SEEDS = (SEED, SEED + 1, SEED + 2)


def cross_validate(x, y, treated):
    predicted = np.empty((len(REPEAT_SEEDS), *y.shape))
    baseline = np.empty_like(predicted)
    for repeat, seed in enumerate(REPEAT_SEEDS):
        splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for train, test in splitter.split(x, treated):
            for j in range(y.shape[1]):
                model = fit_xgb(x.iloc[train], y[train, j], ())
                predicted[repeat, test, j] = model.predict(x.iloc[test])
            for group in (False, True):
                training = train[treated[train] == group]
                testing = test[treated[test] == group]
                baseline[repeat, testing] = y[training].mean(axis=0)
    return predicted, baseline


def metrics(y, predicted, baseline):
    rmse = float(np.sqrt(np.mean((y - predicted)**2)))
    null = float(np.sqrt(np.mean((y - baseline)**2)))
    return {
        "rmse_kwh": rmse, "group_mean_rmse_kwh": null, "relative_rmse_change": rmse / null - 1,
        "mae_kwh": float(np.mean(np.abs(y - predicted))),
        "group_mean_mae_kwh": float(np.mean(np.abs(y - baseline))),
        "r2": r2_score(y, predicted),
    }


def evaluate(project, prediction_file):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    cumulative = json.loads((output / "sb-household-totals.json").read_text())["signals"]
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    treated = frame.index.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if household_counts != prior["households"]:
        raise ValueError("Unexpected change to the cumulative-response sample")

    numbers = [sum(meta["kind"] == signal for meta, _, _ in events) for signal in TARGETS]
    y = frame[list(TARGETS.values())].to_numpy() * numbers
    groups = {"all": np.ones(len(y), dtype=bool), "control": ~treated, "dynamic": treated}
    for j, (kind, n_events) in enumerate(zip(TARGETS, numbers)):
        if n_events != cumulative[kind]["events"]:
            raise ValueError("Unexpected change to cumulative-response event counts")
        for group in ("control", "dynamic"):
            np.testing.assert_allclose(y[groups[group], j].mean(), cumulative[kind]["groups"][group]["mean_kwh"],
                                       atol=1e-10)

    x = frame[selected["history_and_survey"]].assign(on_dynamic_tariff=treated.astype(int))
    predicted, baseline = cross_validate(x, y, treated)
    mean_predicted, mean_baseline = predicted.mean(axis=0), baseline.mean(axis=0)
    predictions = pd.DataFrame({"tariff": np.where(treated, "dynamic", "flat")}, index=frame.index)
    results = {}
    for j, kind in enumerate(TARGETS):
        predictions[f"{kind}_observed_kwh"] = y[:, j]
        predictions[f"{kind}_out_of_fold_kwh"] = mean_predicted[:, j]
        predictions[f"{kind}_group_mean_kwh"] = mean_baseline[:, j]
        results[kind] = {}
        for group, mask in groups.items():
            results[kind][group] = {
                **metrics(y[mask, j], mean_predicted[mask, j], mean_baseline[mask, j]),
                "repeated_cv": [metrics(y[mask, j], pred[mask, j], null[mask, j])
                                for pred, null in zip(predicted, baseline)],
            }
    predictions.to_parquet(prediction_file)
    return {"households": household_counts, "events": dict(zip(TARGETS, numbers)),
            "features": x.columns.tolist(), "folds_per_repeat": N_FOLDS,
            "repeat_seeds": REPEAT_SEEDS, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project, args.predictions), indent=2, allow_nan=False))
