"""Estimate SB ATEs by signal duration using the report's full adjustment."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import boosted_nuisance, household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, N_FOLDS, START, summarize
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_sb_duration_tlearner import TAGS


SIGNALS = {"sb_high": "H", "sb_low": "L"}


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The event windows differ from the main analysis")

    readings = measure(project, dates, events)
    frame, history, survey, _, _, _ = household_features(project, outcomes(readings, events))
    columns = history + survey + ["has_selected_survey_response"]
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "flat": int((~treated).sum())}
    if counts != reference["full_sample"]["households"] or columns != reference["full_sample"]["features"]["all"]:
        raise ValueError("The adjustment differs from the main ATE analysis")

    buckets = {key: [] for key in (*SIGNALS, *TAGS)}
    for meta, delta in iter_event_outcomes(readings.loc[:, frame.index], events):
        if meta["kind"] in SIGNALS:
            entry = (meta["window_hours"][0], delta[0])
            buckets[meta["kind"]].append(entry)
            buckets[meta["tag"]].append(entry)
    targets = np.column_stack([np.mean([delta for _, delta in rows], axis=0) for rows in buckets.values()])
    fitted = boosted_nuisance(frame[columns], targets, treated)
    estimates = dict(zip(buckets, summarize(targets, treated, *fitted), strict=True))

    results = {}
    for kind, prefix in SIGNALS.items():
        key = f"{kind}_signal_kwh"
        np.testing.assert_allclose(targets[:, list(buckets).index(kind)], frame[key], atol=1e-10)
        results[kind] = {}
        for tag in (kind, *(tag for tag in TAGS if tag.startswith(prefix))):
            hours = np.mean([duration for duration, _ in buckets[tag]])
            aipw = estimates[tag]["aipw"]
            tmle = estimates[tag]["tmle"]["estimate"]
            if tag == kind:
                for method in ("aipw", "tmle"):
                    expected = reference["full_sample"]["outcomes"][key]["all"][method]
                    np.testing.assert_allclose(estimates[tag][method]["estimate"], expected["estimate"], atol=1e-9)
            results[kind]["pooled" if tag == kind else tag[1:]] = {
                "events": len(buckets[tag]), "mean_hours": float(hours),
                "kwh_per_event": {"aipw": aipw, "tmle": tmle},
                "kwh_per_hour": {
                    "aipw": {"estimate": aipw["estimate"] / hours, "ci95": [v / hours for v in aipw["ci95"]]},
                    "tmle": tmle / hours,
                },
            }
    return {
        "households": counts, "features": columns, "folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS,
        "interval_method": reference["interval_method"], "signals": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
