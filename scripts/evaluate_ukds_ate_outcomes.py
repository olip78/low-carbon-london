"""Compare the event-only and event-minus-reference ATE on the same household folds."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_cnn16_ate import common_sample, fit_models, population
from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, POOLED, PROPENSITY_FLOOR, SEED, START, estimating_terms, interval,
)
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar

ENDPOINTS = ("event_only", "event_minus_reference", "reference_effect")


def levels(measurements, events):
    event_levels, reference_levels = defaultdict(list), defaultdict(list)
    offset = 0
    for meta, _, references in events:
        n = len(references) + 1
        windows = measurements.iloc[offset:offset + 3 * n].to_numpy().reshape(n, 3, -1)
        offset += 3 * n
        metrics = {f"{meta['kind']}_signal_kwh": windows[:, 0]}
        if meta["kind"] == "cm":
            total = windows.sum(axis=1)
            metrics["cm_share_pp"] = np.divide(100 * windows[:, 0], total,
                                               out=np.full_like(total, np.nan), where=total > 0)
        for key, values in metrics.items():
            event_levels[key].append(values[0])
            reference_levels[key].append(values[1:].mean(axis=0))
    assert offset == len(measurements)

    def average(data):
        return pd.DataFrame({key: np.mean(data[key], axis=0) for key in POOLED}, index=measurements.columns)

    return average(event_levels), average(reference_levels)


def pair_bootstrap(y, d, fit):
    m0, m1, e = fit
    prediction_gap, correction, _, _ = estimating_terms(y, d, m0, m1, e, PROPENSITY_FLOOR)
    scores = prediction_gap + correction
    event, delta = np.split(scores, 2, axis=1)
    # Both estimates use the same propensity. By linearity this is the reference AIPW score
    # with reference outcome predictions implied by the two fitted outcome models.
    scores = np.stack((event, delta, event - delta), axis=1)
    point = scores.mean(axis=0)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(mask) for mask in (~d, d)]
    draws = np.empty((BOOTSTRAPS, *point.shape))
    for b in range(BOOTSTRAPS):
        selected = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        draws[b] = scores[selected].mean(axis=0)
    np.testing.assert_allclose(draws[:, 0] - draws[:, 1], draws[:, 2], atol=1e-12)
    return {key: {name: interval(point[i, j], draws[:, i, j]) for i, name in enumerate(ENDPOINTS)}
            for j, key in enumerate(POOLED)}


def run(project, bundle):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == prior["used_events"] and excluded == prior["excluded_events"]
    energy = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(energy, events))
    sample = common_sample(frame, history, bundle)
    event, reference = levels(energy.loc[:, sample.index], events)
    np.testing.assert_allclose((event - reference).to_numpy(), sample[list(POOLED)].to_numpy(), atol=1e-10)
    event = event.add_prefix("event_")
    sample = sample.join(event, validate="one_to_one")
    y, d, fits = fit_models(sample, history, [], bundle, np.ones(len(sample), dtype=bool),
                            (*event.columns, *POOLED))
    assert population(d) == {"dynamic": 705, "flat": 2600}
    results = {name: pair_bootstrap(y, d, fit) for name, fit in fits.items()}
    saved = json.loads((project / "output/eda/forecast-cnn16-ate.json").read_text())["outcomes"]
    for name, models in results.items():
        for key, row in models.items():
            previous = saved[key]["models"][name]["aipw"]
            observed = row["event_minus_reference"]
            np.testing.assert_allclose(observed["estimate"], previous["estimate"], atol=1e-12)
            np.testing.assert_allclose(observed["ci95"], previous["ci95"], atol=1e-12)
    return {
        "households": population(d), "household_folds": len([name for name in bundle.files if name.startswith("test_")]),
        "method": "Cross-fitted AIPW with XGBoost outcome and propensity models.",
        "comparisons": "The two outcomes use the same events, households, covariates, propensity estimates, and bootstrap draws.",
        "reference_effect": "Event-only ATE minus event-to-reference ATE. Reference-window outcome predictions are implied by the two outcome fits.",
        "interval_method": "Paired tariff-stratified household bootstrap conditional on fixed events and nuisance fits.",
        "bootstrap_draws": BOOTSTRAPS, "seed": SEED, "results": results,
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
