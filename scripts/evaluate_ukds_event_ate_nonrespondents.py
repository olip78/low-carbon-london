"""Compare event responses by baseline questionnaire coverage."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, METHODS, POOLED, PROPENSITY_FLOOR, START,
    feature_sets, interval, match, measure, nuisance_predictions, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import compare, propensity_diagnostics


def household_counts(treated):
    return {"dynamic": int(treated.sum()), "control": int((~treated).sum())}


def evaluate_subset(frame, feature_sets):
    y = frame[list(POOLED)].to_numpy()
    treated = frame.index.str.startswith("D")
    fits = [nuisance_predictions(frame[columns], y, treated) for columns in feature_sets.values()]
    raw, raw_draws, adjusted, adjusted_draws = compare(y, treated, fits)
    results = {}
    for j, outcome in enumerate(POOLED):
        result = {
            "event_response_means": {"dynamic": float(y[treated, j].mean()),
                                     "control": float(y[~treated, j].mean())},
            "unadjusted": interval(raw[j], raw_draws[:, j]),
        }
        for variant_index, variant in enumerate(feature_sets):
            methods = {}
            for method_index, method in enumerate(METHODS):
                point = adjusted[variant_index, method_index, j]
                draws = adjusted_draws[:, variant_index, method_index, j]
                methods[method] = {
                    **interval(point, draws),
                    "change_vs_unadjusted": interval(point - raw[j], draws - raw_draws[:, j]),
                }
            result[f"with_{variant}"] = methods
        results[outcome] = result
    diagnostics = {variant: propensity_diagnostics(fit[2], treated)
                   for variant, fit in zip(feature_sets, fits)}
    return {"households": household_counts(treated), **diagnostics["history"],
            "feature_set_diagnostics": diagnostics, "outcomes": results}


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    benchmark = json.loads((output / "event-ate-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [row for row, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("This comparison must use the original event calendar")

    readings = measure(project, dates, events)
    directory = project / "data" / "processed" / "ukds-7857"
    frame, features = feature_sets(directory, outcomes(readings, events).dropna())
    treated = frame.index.str.startswith("D")
    counts = household_counts(treated)
    if counts != benchmark["households"]:
        raise ValueError("Unexpected change to the original event sample")

    survey = pd.read_csv(directory / "households.csv", index_col="Household_id",
                         usecols=["Household_id", "has_appliance_block"])
    has_baseline = survey["has_appliance_block"].reindex(frame.index)
    if has_baseline.isna().any():
        raise ValueError("Missing questionnaire coverage flag on the event sample")
    answered_selected = frame[features["survey"]].notna().any(axis=1)
    if (answered_selected & ~has_baseline).any():
        raise ValueError("Selected answers found outside the baseline questionnaire")
    if household_counts(treated[answered_selected.to_numpy()]) != benchmark["survey_coverage"]["at_least_one_answer"]:
        raise ValueError("The selected fields must reproduce the published coverage counts")

    history_diagnostics = benchmark["feature_sets"]["history"]
    if history_diagnostics["features"] != features["history"]:
        raise ValueError("The comparisons must use the same history features")
    full_sample = {
        "households": counts,
        "propensity_roc_auc_oof": history_diagnostics["propensity_roc_auc_oof"],
        "overlap": history_diagnostics["overlap"],
        "feature_set_diagnostics": {
            variant: {k: v for k, v in benchmark["feature_sets"][variant].items() if k != "features"}
            for variant in ("history", "history_and_survey")
        },
        "outcomes": {},
    }
    for outcome in POOLED:
        saved = benchmark["outcomes"][outcome]
        np.testing.assert_allclose(
            frame.loc[treated, outcome].mean() - frame.loc[~treated, outcome].mean(),
            saved["unadjusted"]["estimate"], atol=1e-10,
        )
        full_sample["outcomes"][outcome] = {
            "event_response_means": {"dynamic": float(frame.loc[treated, outcome].mean()),
                                     "control": float(frame.loc[~treated, outcome].mean())},
            "unadjusted": saved["unadjusted"],
            "with_history": saved["with_history"],
            "with_history_and_survey": saved["with_history_and_survey"],
        }

    history_only = {"history": features["history"]}
    combined = {**history_only, "history_and_survey": features["history_and_survey"]}
    without_answers = evaluate_subset(frame.loc[~has_baseline], history_only)
    without_answers["survey_fields_all_missing"] = True
    for result in without_answers["outcomes"].values():
        result["with_history_and_survey"] = result["with_history"]

    return {
        "full_sample_households": counts,
        "bootstrap_draws": BOOTSTRAPS,
        "propensity_floor": PROPENSITY_FLOOR,
        "history_features": features["history"],
        "survey_features": features["survey"],
        "subsets": {
            "no_baseline_questionnaire_answers": without_answers,
            "with_baseline_questionnaire_answers": evaluate_subset(frame.loc[has_baseline], combined),
            "all_households": full_sample,
            "no_answers_in_selected_fields": evaluate_subset(frame.loc[~answered_selected], history_only),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
