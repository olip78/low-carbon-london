"""Estimate SB tariff effects by London start time within window length."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import boosted_nuisance, household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, N_FOLDS, START, interval
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_load_did import london_start
from evaluate_ukds_sb_window_aipw import aipw_scores, bootstrap


DURATIONS = (3, 6, 12)
PRICES = ("sb_high", "sb_low")
REFERENCE_START = "05:00"


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-ate-report.json").read_text())
    by_duration = json.loads((output / "sb-duration-report.json").read_text())["signals"]
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The events differ from the main analysis")

    readings = measure(project, dates, events)
    frame, history, survey, _, _, _ = household_features(project, outcomes(readings, events))
    columns = history + survey + ["has_selected_survey_response"]
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "flat": int((~treated).sum())}
    full = reference["full_sample"]
    if counts != full["households"] or columns != full["features"]["all"]:
        raise ValueError("The household sample or feature set differs from the main analysis")

    buckets = defaultdict(list)
    for (_, windows, _), (meta, delta) in zip(
            events, iter_event_outcomes(readings.loc[:, frame.index], events), strict=True):
        hours = meta["window_hours"][0]
        if meta["kind"] not in PRICES or hours not in DURATIONS:
            continue
        start = london_start(windows[0])[0]
        key = (meta["kind"], int(hours), start.strftime("%H:%M"))
        buckets[key].append((start.isoformat(), delta[0]))

    groups = sorted(buckets)
    targets = np.column_stack([np.mean([delta for _, delta in buckets[key]], axis=0) for key in groups])
    m0, m1, e = boosted_nuisance(frame[columns], targets, treated)
    scores = aipw_scores(targets, treated, (m0, m1, e))
    point, draws = scores.mean(axis=0), bootstrap(scores, treated)

    signals = {price: {str(hours): {} for hours in DURATIONS} for price in PRICES}
    index = {key: i for i, key in enumerate(groups)}
    for j, (price, hours, start) in enumerate(groups):
        k = index[price, hours, REFERENCE_START]
        stamps, event_deltas = zip(*buckets[price, hours, start], strict=True)
        event_estimates = aipw_scores(np.column_stack(event_deltas), treated,
                                      (m0[:, [j]], m1[:, [j]], e)).mean(axis=0)
        np.testing.assert_allclose(event_estimates.mean(), point[j], atol=1e-10)
        signals[price][str(hours)][start] = {
            "events": len(stamps), "start_datetimes_london": list(stamps),
            "kwh_per_event": interval(point[j], draws[:, j]),
            "kwh_per_hour": interval(point[j] / hours, draws[:, j] / hours),
            "difference_from_05_00_kwh_per_event": (
                None if j == k else interval(point[j] - point[k], draws[:, j] - draws[:, k])
            ),
            "event_estimates_fixed_cell_models_kwh": [float(x) for x in event_estimates],
        }
    for price, durations in signals.items():
        for hours, cells in durations.items():
            if sum(cell["events"] for cell in cells.values()) != by_duration[price][hours]["events"]:
                raise ValueError(f"Unexpected calendar coverage for {price}, {hours} h")
    return {
        "households": counts, "features": columns, "folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS,
        "reference_start_london": REFERENCE_START,
        "interval_method": "Paired, stratified household percentile bootstrap with fixed event calendar and fixed out-of-fold nuisance predictions. Intervals are pointwise.",
        "signals": signals,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
