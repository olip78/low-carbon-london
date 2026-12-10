"""Compare the daily profile and variability blocks of pre-trial meter features."""
import argparse
import json
from pathlib import Path

import pandas as pd

from evaluate_ukds_event_ate import END, HALF_HOUR, N_FOLDS, POOLED, START, feature_sets, match, measure, outcomes, read_calendar
from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_weekly_stability import baseline_predictions, predictions


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "weekly-stability-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(project / "data" / "processed" / "ukds-7857",
                                   outcomes(readings, events).dropna())
    treated = frame.index.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    saved = reference["variants"]["history"]
    if household_counts != reference["households"] or selected["history"] != saved["columns"]:
        raise ValueError("Unexpected change to the history benchmark")

    day_columns = [name for name in selected["history"] if name.startswith("profile_")]
    weekly_columns = [name for name in selected["history"] if name not in day_columns]
    daily = select_variants(frame[day_columns])
    if daily["volume_and_shape"] != day_columns or len(weekly_columns) != 18:
        raise ValueError("Unexpected daily and weekly feature blocks")
    variants = {
        "daily_profile": day_columns,
        "weekly_variability": weekly_columns,
        "daily_volume": daily["volume"],
        "daily_mean_shape": daily["shape_means"],
        "daily_shape_variability": daily["shape_variation"],
        "all_shape_variability": daily["shape_variation"] + weekly_columns,
    }
    y = frame[list(POOLED)].to_numpy()
    baseline = baseline_predictions(y, treated)
    scores = {name: {"columns": columns, **predictions(frame[columns], y, treated, baseline)}
              for name, columns in variants.items()}
    scores["full_history"] = saved
    return {"households": household_counts, "folds": N_FOLDS, "variants": scores}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
