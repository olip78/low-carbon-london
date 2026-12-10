"""Measure the value of complete survey answers for SB and CM uplift rankings."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_cm_uplift import CUTOFF as CM_CUTOFF
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, POOLED, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import DIRECTION, dr_scores, nuisance
from evaluate_ukds_sb_duration_tlearner import used_calendar_slots
from evaluate_ukds_sb_temporal_uplift import CUTOFF as SB_CUTOFF, ranks_in_fold, split_calendar
from evaluate_ukds_sb_uplift import OUTER_FOLDS, learn, validation


def compare_features(designs, train_y, test_y, d):
    scores = np.full_like(test_y, np.nan)
    ranks = {name: np.full_like(test_y, np.nan) for name in designs}
    predictions = {name: np.full_like(test_y, np.nan) for name in designs}
    ties = np.random.default_rng(SEED).permutation(len(d))
    full = designs["history_and_survey"]
    folds = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(full, d):
        fit = nuisance(full.iloc[train], test_y[train], d[train], full.iloc[test])
        scores[test] = dr_scores(test_y[test], d[test], fit)
        for name, x in designs.items():
            settings = nuisance(x.iloc[train], train_y[train], d[train], x.iloc[test])
            effect = learn(x.iloc[train], train_y[train], d[train], x.iloc[test], settings[2], x_only=True)["x_learner"]
            predictions[name][test] = effect
            ranks[name][test] = ranks_in_fold(effect * DIRECTION, ties[test])
    if not all(np.isfinite(a).all() for a in (scores, *predictions.values(), *ranks.values())):
        raise ValueError("Missing out-of-fold values")
    return validation(scores, ranks, predictions, d, ties, outcome_names=POOLED, direction=DIRECTION,
                      paired_models=(("history_and_survey", "history"), ("survey", "history")))


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())["nine_answers"]
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    readings = measure(project, dates, events)
    frame, history, _, core, complete, _ = household_features(project, outcomes(readings, events))
    frame = frame.loc[complete]
    survey = frame[core].rename(columns=lambda name: name.removeprefix("core_"))
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    if counts != reference["households"]:
        raise ValueError("Unexpected complete-survey sample")
    designs = {"history": frame[history], "survey": survey, "history_and_survey": frame[history].join(survey)}
    y = frame[list(POOLED)].to_numpy()

    sb_early, sb_late, _ = split_calendar(events, SB_CUTOFF)
    cm_all = [i for i, event in enumerate(events) if event[0]["kind"] == "cm"]
    cm_early = [i for i in cm_all if events[i][0]["day"] < CM_CUTOFF]
    cm_late = [i for i in cm_all if events[i][0]["day"] >= CM_CUTOFF]
    assert not set().union(*(used_calendar_slots(events[i]) for i in cm_early)) & set().union(
        *(used_calendar_slots(events[i]) for i in cm_late))
    assert len(cm_early) == 9 and len(cm_late) == 4
    observed = list(iter_event_outcomes(readings.loc[:, frame.index], events))

    def targets(sb, cm):
        columns = [[observed[i][1][0] for i in sb if observed[i][0]["kind"] == kind]
                   for kind in ("sb_high", "sb_low")]
        columns.extend([[observed[i][1][j] for i in cm] for j in (0, 3)])
        return np.column_stack([np.mean(values, axis=0) for values in columns])

    all_sb = [i for i, event in enumerate(events) if event[0]["kind"].startswith("sb_")]
    np.testing.assert_allclose(targets(all_sb, cm_all), y, atol=1e-10)
    full = compare_features(designs, y, y, d)
    print("Completed full-calendar cross-validation", file=sys.stderr, flush=True)
    temporal = compare_features(designs, targets(sb_early, cm_early), targets(sb_late, cm_late), d)
    return {"households": counts, "features": {name: data.columns.tolist() for name, data in designs.items()},
            "temporal_cutoffs": {"sb": SB_CUTOFF, "cm": CM_CUTOFF}, "folds": OUTER_FOLDS,
            "bootstrap_draws": BOOTSTRAPS, "evaluation_features": "history_and_survey",
            "results": {"full": full, "late": temporal}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    print(json.dumps(evaluate(parser.parse_args().project), indent=2, allow_nan=False))
