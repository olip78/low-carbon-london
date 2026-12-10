"""Check whether extreme households or individual events drive the CM contrasts."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import trim_mean

from evaluate_ukds_event_ate import END, HALF_HOUR, START, match, measure, outcomes, read_calendar
from evaluate_ukds_event_tlearner import iter_event_outcomes


TAIL = .05


def gap(values, treated):
    return values[..., treated].mean(axis=-1) - values[..., ~treated].mean(axis=-1)


def tail_summary(values, answered):
    n = int(TAIL * len(values))
    order = np.argsort(values, kind="stable")
    lower, upper = order[:n], order[-n:]
    return {
        "share_with_answers": float(answered.mean()),
        "tails": {
            name: {"households": n, "with_answers": int(answered[indices].sum()),
                   "share_with_answers": float(answered[indices].mean()),
                   "response_range": [float(values[indices].min()), float(values[indices].max())]}
            for name, indices in (("lower", lower), ("upper", upper))
        },
        "ties_at_cutoffs": bool(values[order[n - 1]] == values[order[n]]
                                or values[order[-n]] == values[order[-n - 1]]),
    }


def family_checks(values, treated):
    raw = gap(values, treated)
    dynamic, control = values[treated], values[~treated]
    # Exact change in the two-group contrast after deleting each household.
    influence = np.where(treated, (dynamic.mean() - values) / (len(dynamic) - 1),
                         (values - control.mean()) / (len(control) - 1))
    by_influence = np.argsort(-np.abs(influence), kind="stable")
    without = {}
    for n in (1, 2, 5):
        keep = np.ones(len(values), dtype=bool)
        keep[by_influence[:n]] = False
        without[str(n)] = float(gap(values[keep], treated[keep]))
    return {
        "raw": float(raw),
        "trimmed_5pct_each_tail_within_tariff": float(trim_mean(dynamic, TAIL) - trim_mean(control, TAIL)),
        "leave_one_household_out_range": [float(raw + influence.min()), float(raw + influence.max())],
        "without_largest_household_influences": without,
    }


def event_checks(event_gaps, dates):
    def extremes(n):
        combinations_to_drop = list(combinations(range(len(dates)), n))
        estimates = [(event_gaps.sum() - event_gaps[list(indices)].sum()) / (len(dates) - n)
                     for indices in combinations_to_drop]
        return {
            name: {"gap": float(estimates[i]), "removed_events": [dates[k] for k in combinations_to_drop[i]]}
            for name, i in (("min", np.argmin(estimates)), ("max", np.argmax(estimates)))
        }

    return {"by_event": dict(zip(dates, event_gaps.tolist())),
            "leave_one_event_out": extremes(1),
            "leave_two_events_out": extremes(2)}


def metric_checks(matrix, treated, answered, dates):
    values = matrix.mean(axis=0)
    selection = {"all": np.ones(len(values), dtype=bool), "with_answers": answered, "without_answers": ~answered}
    results, event_gaps = {}, {}
    for population, mask in selection.items():
        event_gaps[population] = gap(matrix[:, mask], treated[mask])
        results[population] = {**family_checks(values[mask], treated[mask]),
                               **event_checks(event_gaps[population], dates)}
    coverage_gap = event_gaps["with_answers"] - event_gaps["without_answers"]
    return {
        "coverage_by_response_tail": {name: tail_summary(values[mask], answered[mask])
                                      for name, mask in (("dynamic", treated), ("control", ~treated))},
        "contrasts": results,
        "with_minus_without_answers": {"mean_gap_difference": float(coverage_gap.mean()),
                                       **event_checks(coverage_gap, dates)},
    }


def evaluate(project):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-ate-nonrespondents.json").read_text())
    meter_dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), meter_dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, meter_dates, events)
    common = outcomes(readings, events).dropna()
    meter_ids = common.index
    treated = meter_ids.str.startswith("D")
    survey = pd.read_csv(project / "data/processed/ukds-7857/households.csv", index_col="Household_id",
                         usecols=["Household_id", "has_appliance_block"])
    flags = survey["has_appliance_block"].reindex(meter_ids)
    if flags.isna().any():
        raise ValueError("Missing survey coverage flags")
    answered = flags.to_numpy()
    cm = [(meta, delta) for meta, delta in iter_event_outcomes(readings.loc[:, meter_ids], events)
          if meta["kind"] == "cm"]
    dates = [meta["day"] for meta, _ in cm]
    hours = np.array([meta["window_hours"][0] for meta, _ in cm])
    measurements = np.stack([delta[[0, 3]] for _, delta in cm])
    populations = {"all": "all_households", "with_answers": "with_baseline_questionnaire_answers",
                   "without_answers": "no_baseline_questionnaire_answers"}
    results = {}
    for name, matrix in zip(("cm_signal_kwh", "cm_share_pp"), measurements.transpose(1, 0, 2)):
        np.testing.assert_allclose(matrix.mean(axis=0), common[name].to_numpy(), atol=1e-10)
        check = metric_checks(matrix, treated, answered, dates)
        for label, saved_key in populations.items():
            saved = reference["subsets"][saved_key]["outcomes"][name]["unadjusted"]["estimate"]
            np.testing.assert_allclose(check["contrasts"][label]["raw"], saved, atol=1e-10)
        results[name] = check
    results["cm_signal_kwh_per_high_price_hour"] = metric_checks(
        measurements[:, 0] / hours[:, None], treated, answered, dates
    )
    return {"tail_fraction_each_side": TAIL,
            "events": [{"start": meta["day"], "window_hours": meta["window_hours"]} for meta, _ in cm],
            "metrics": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
