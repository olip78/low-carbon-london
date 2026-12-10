"""Estimate aggregate high-price-window load reductions in the dynamic-tariff group."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import boosted_nuisance, household_features
from evaluate_ukds_att_sensitivity import counts, weighted_contrast
from evaluate_ukds_cnn16_ate import common_sample, fit_models
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, PROPENSITY_FLOOR, SEED, START, interval
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar

KINDS = ("sb_high", "cm")
OUTCOMES = tuple(f"{name}_signal_kwh" for name in KINDS)


def observed_high_price(events, measurements):
    rows = {kind: [] for kind in KINDS}
    window_hours = {kind: [] for kind in KINDS}
    offset = 0
    recorded = []
    for meta, windows, references in events:
        if meta["kind"] in rows:
            rows[meta["kind"]].append(measurements.iloc[offset].to_numpy())
            window_hours[meta["kind"]].append(len(windows[0]) / 2)
            recorded.extend(windows[0])
        offset += 3 * (1 + len(references))
    assert offset == len(measurements)
    assert len(recorded) == len(set(recorded))
    actual = pd.DataFrame({kind: np.sum(values, axis=0) for kind, values in rows.items()},
                          index=measurements.columns)
    return actual, window_hours


def impact(y, actual, d, fit, hours):
    mu0, _, e = fit
    p = np.clip(e, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    odds = p / (1 - p)
    n_events = np.array([len(hours[kind]) for kind in KINDS])
    durations = np.array([sum(hours[kind]) for kind in KINDS])
    duration = np.append(durations, durations.sum())

    def statistics(treated, control):
        treated_total = actual[treated].sum(axis=0)
        per_household_delta = (y[treated] - mu0[treated]).mean(axis=0) - np.average(
            y[control] - mu0[control], axis=0, weights=odds[control])
        aggregate_delta = per_household_delta * len(treated) * n_events
        actual_kwh = np.append(treated_total, treated_total.sum())
        change_kwh = np.append(aggregate_delta, aggregate_delta.sum())
        baseline = actual_kwh - change_kwh
        assert np.all(baseline > 0)
        return np.stack((actual_kwh, baseline, change_kwh, 100 * change_kwh / baseline, change_kwh / duration))

    tr, co = np.flatnonzero(d), np.flatnonzero(~d)
    point = statistics(tr, co)
    np.testing.assert_allclose(point[2, :2] / (len(tr) * n_events), weighted_contrast((y - mu0).T, d, odds))
    rng = np.random.default_rng(SEED)
    draws = np.stack([statistics(rng.choice(tr, len(tr), replace=True), rng.choice(co, len(co), replace=True))
                      for _ in range(BOOTSTRAPS)])
    metrics = ("observed_kwh", "counterfactual_kwh", "change_kwh", "change_percent", "mean_change_kw")
    labels = (*KINDS, "combined")
    return {key: {metric: interval(point[i, j], draws[:, i, j]) for i, metric in enumerate(metrics)}
            for j, key in enumerate(labels)}


def run(project, features):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prev = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == prev["used_events"] and excluded == prev["excluded_events"]
    measurements = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(measurements, events))
    actual, windows = observed_high_price(events, measurements)
    full_d = frame.index.str.startswith("D")
    assert counts(full_d) == {"dynamic": 817, "flat": 3071}
    full_y = frame[list(OUTCOMES)].to_numpy()
    full = boosted_nuisance(frame[history], full_y, full_d)
    full_results = impact(full_y, actual.loc[frame.index].to_numpy(), full_d, full, windows)
    att = json.loads((project / "output/eda/att-sensitivity.json").read_text())["results"]
    for j, kind in enumerate(KINDS):
        effect = np.array([full_results[kind]["change_kwh"]["estimate"], *full_results[kind]["change_kwh"]["ci95"]])
        reference = att[OUTCOMES[j]]["att_all"]
        np.testing.assert_allclose(effect / (full_d.sum() * len(windows[kind])),
                                   [reference["estimate"], *reference["ci95"]], atol=.004, rtol=0)
    print("Estimated aggregate load for all 817 dynamic-tariff households.", flush=True)

    sample = common_sample(frame, history, features)
    y, d, fits = fit_models(sample, history, [], features, np.ones(len(sample), dtype=bool), OUTCOMES)
    assert counts(d) == {"dynamic": 705, "flat": 2600}
    actual_matched = actual.loc[sample.index].to_numpy()
    return {
        "definition": "100 * (observed high-price-window kWh minus counterfactual kWh) / counterfactual kWh. "
                      "Counterfactual total is observed demand less the aggregate augmented matched-window ATT.",
        "target": "Dynamic-tariff households, over the trial high-price windows only.",
        "interval_method": "Tariff-stratified household bootstrap conditional on fixed events and nuisance fits.",
        "bootstrap_draws": BOOTSTRAPS,
        "events": {kind: len(windows[kind]) for kind in KINDS},
        "window_hours": {kind: sum(windows[kind]) for kind in KINDS},
        "full_households": counts(full_d), "common_households": counts(d),
        "full_handcrafted": full_results,
        "common_handcrafted": impact(y, actual_matched, d, fits["handcrafted"], windows),
        "common_cnn16": impact(y, actual_matched, d, fits["cnn16"], windows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fold-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.fold_inputs) as archive:
        result = run(args.project, archive)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
