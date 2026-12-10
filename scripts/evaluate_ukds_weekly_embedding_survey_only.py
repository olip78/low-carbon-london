"""Estimate survey-only ATE on the same nine-answer cohort as the CNN comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import estimate, household_features
from evaluate_ukds_event_ate import END, HALF_HOUR, POOLED, START
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_weekly_embedding import prepare_weeks


def run(project, cache):
    _, _, _, _, _, ids, _ = prepare_weeks(cache)
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    event_reference = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == event_reference["used_events"]
    assert excluded == event_reference["excluded_events"]
    frame, _, _, core, complete, _ = household_features(
        project, outcomes(measure(project, dates, events), events))
    answered = frame.loc[complete]
    sample = answered.loc[answered.index.intersection(pd.Index(ids))]
    assert len(core) == 9 and sample[core].notna().all().all()
    result = estimate(sample, {"survey_only": core})
    prior = json.loads((project / "output/eda/weekly-embedding-ate.json").read_text())
    reference = prior["samples"]["cnn_eligible_nine_answers"]
    assert result["households"] == reference["households"]
    for key in POOLED:
        np.testing.assert_equal(result["outcomes"][key]["unadjusted"], reference["outcomes"][key]["unadjusted"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.project, args.cache), indent=2, allow_nan=False) + "\n")
