"""Estimate SB ATE over the first three hours, with common local start times."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_event_ate import nuisance_predictions, summarize
from evaluate_ukds_event_tlearner import (
    END, HALF_HOUR, START, feature_sets, iter_event_outcomes, match, measure, outcomes, read_calendar,
)
from evaluate_ukds_load_did import london_start
from evaluate_ukds_sb_duration_tlearner import TAGS

COMMON_STARTS = ("05:00", "11:00", "17:00")
FIRST_SLOTS = 6


def limit_window(event):
    details, windows, references = event
    start = london_start(windows[0])[0].strftime("%H:%M")
    meta = {**details, "start_local": start}
    return (meta, [windows[0][:FIRST_SLOTS], *windows[1:]],
            [[reference[0][:FIRST_SLOTS], *reference[1:]] for reference in references])


def run(project, previous, prior_ate):
    grid = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), grid)
    if [row for row, _, _ in events] != previous["used_events"] or excluded != previous["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    truncated = [limit_window(row) for row in events if row[0]["tag"] in TAGS]
    energy = measure(project, grid, [*events, *truncated])
    offset = sum(3 * (1 + len(reference)) for _, _, reference in events)
    common = outcomes(energy.iloc[:offset], events).dropna()
    frame, sets = feature_sets(project / "data/processed/ukds-7857", common)
    x = frame[sets["history"]]
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if counts != previous["households"]:
        raise ValueError("Unexpected change to the sample")

    starts = {tag: {} for tag in TAGS}
    for details, change in iter_event_outcomes(energy.iloc[offset:].loc[:, frame.index], truncated):
        starts[details["tag"]].setdefault(details["start_local"], []).append(change[0])
    all_starts, common_starts = {}, {}
    for tag, spans in starts.items():
        all_starts[tag] = np.mean([value for rows in spans.values() for value in rows], axis=0)
        if all(stamp in spans for stamp in COMMON_STARTS):
            common_starts[tag] = np.mean([np.mean(spans[stamp], axis=0) for stamp in COMMON_STARTS], axis=0)

    y = np.column_stack((*all_starts.values(), *common_starts.values()))
    m0, m1, e = nuisance_predictions(x, y, treated)
    estimates = summarize(y, treated, m0, m1, e)
    first, standardized = estimates[:len(TAGS)], estimates[len(TAGS):]
    first = dict(zip(TAGS, first))
    standardized = dict(zip(common_starts, standardized))
    for tag in ("H3", "L3"):
        for method in ("t_learner", "aipw", "tmle"):
            np.testing.assert_allclose(first[tag][method]["estimate"], prior_ate["ate"][tag][method]["estimate"],
                                       atol=1e-8, rtol=2e-6)
    return {
        "households": counts, "first_hours": FIRST_SLOTS / 2, "common_start_local": COMMON_STARTS,
        "duration": {
            tag: {
                "events_by_start_local": dict(sorted(Counter({stamp: len(rows) for stamp, rows in spans.items()}).items())),
                "first_three_all_starts": first[tag],
                "first_three_common_starts_equal_weight": standardized.get(tag),
                "whole_window_ate": {method: prior_ate["ate"][tag][method] for method in ("t_learner", "aipw", "tmle")},
                "first_three_raw_by_start": {stamp: float(np.mean(rows, axis=0)[treated].mean()
                                                         - np.mean(rows, axis=0)[~treated].mean())
                                             for stamp, rows in sorted(spans.items())},
            }
            for tag, spans in starts.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    outputs = args.project / "output/eda"
    previous = json.loads((outputs / "event-tlearner.json").read_text())
    prior_ate = json.loads((outputs / "event-ate.json").read_text())
    print(json.dumps(run(args.project, previous, prior_ate), indent=2, allow_nan=False))
