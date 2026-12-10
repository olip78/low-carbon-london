"""Estimate changes in electricity use on matched no-signal dates and hours."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_aligned_reference_did import energy_at
from evaluate_ukds_ate_report import boosted_fold, household_features
from evaluate_ukds_cnn16_ate import common_sample, population
from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, N_FOLDS, POOLED, PROPENSITY_FLOOR,
    SEED, START, estimating_terms, interval,
)
from evaluate_ukds_event_tlearner import match, read_calendar
from evaluate_ukds_load_did import london_start, trial_day
from evaluate_ukds_no_signal_did import SHIFT, calendars, meter_days

DAILY = "quiet_day_kwh"
KEYS = (DAILY, *POOLED)


def reference_outcomes(grid, days, quiet, events):
    daily = {}
    for period, readings in grid.items():
        anchors = quiet - SHIFT if period == "pre" else quiet
        positions = days[period].get_indexer(anchors)
        if (positions < 0).any():
            raise ValueError(f"Unmatched quiet days in {period}")
        daily[period] = readings[:, positions].sum(axis=2).mean(axis=1)
    eligible = set(quiet)
    collected = {period: defaultdict(list) for period in grid}
    templates = defaultdict(list)
    for meta, _, references in events:
        period_values = {period: defaultdict(list) for period in grid}
        for window_set in references:
            local_days = trial_day(london_start(np.concatenate(window_set)))
            if not set(local_days).issubset(eligible):
                continue
            kind = meta["kind"]
            for period, readings in grid.items():
                windows = np.column_stack([
                    energy_at(readings, days[period], stamps, pre=period == "pre")
                    for stamps in (window_set if kind == "cm" else window_set[:1])
                ])
                period_values[period][f"{kind}_signal_kwh"].append(windows[:, 0])
                if kind == "cm":
                    total = windows.sum(axis=1)
                    share = np.divide(100 * windows[:, 0], total,
                                      out=np.full(total.shape, np.nan), where=total > 0)
                    period_values[period]["cm_share_pp"].append(share)

        for period, values in period_values.items():
            for key, references_for_event in values.items():
                collected[period][key].append(np.mean(references_for_event, axis=0))
        if period_values["post"]:
            templates[meta["kind"]].append(meta["day"])

    # Average matched references within each template before giving each template equal weight.
    outcomes = {
        period: np.column_stack((daily[period], *[np.mean(values[key], axis=0) for key in POOLED]))
        for period, values in collected.items()
    }
    return outcomes, templates


def paired_scores(bundle, y, d, rows, representation):
    scores = np.full(y.shape, np.nan)
    positions = np.full(len(rows), -1)
    positions[rows] = np.arange(len(y))
    for fold in range(1, N_FOLDS + 1):
        train, test = (positions[bundle[f"{part}_{fold}"]] for part in ("train", "test"))
        train, test = train[train >= 0], test[test >= 0]
        key = "manual" if representation == "handcrafted" else f"recentcnn16_{fold}"
        x = pd.DataFrame(bundle[key][rows])
        m0, m1, e = boosted_fold(x.iloc[train], y[train], d[train], x.iloc[test])
        gap, correction, _, _ = estimating_terms(y[test], d[test], m0, m1, e, PROPENSITY_FLOOR)
        scores[test] = gap + correction
        print(f"Reference DiD fold {fold}/{N_FOLDS} for {len(y)} households.", flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Missing out-of-fold AIPW scores")
    return scores


def summarize(scores, d):
    pre, post = np.split(scores, 2, axis=1)
    terms = np.stack((pre, post, post - pre), axis=1)
    point = terms.mean(axis=0)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(d == arm) for arm in (False, True)]
    draws = np.empty((BOOTSTRAPS, *point.shape))
    for b in range(BOOTSTRAPS):
        selected = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        draws[b] = terms[selected].mean(axis=0)
    np.testing.assert_allclose(draws[:, 1] - draws[:, 0], draws[:, 2], atol=1e-12)
    return {
        key: {name: interval(point[i, j], draws[:, i, j])
              for i, name in enumerate(("pre_gap", "post_gap", "did"))}
        for j, key in enumerate(KEYS)
    }


def run(project, bundle, representation="cnn16"):
    processed = project / "data/processed/ukds-7857/households.csv"
    groups = pd.read_csv(processed, usecols=["Household_id", "group"], index_col="Household_id")
    all_features, history, _, _, _, _ = household_features(project, pd.DataFrame(index=groups.index))
    sample = common_sample(all_features, history, bundle)
    panel = groups.loc[sample.index]
    grids, days = meter_days(project, panel)
    order = panel.index[panel["group"].eq("N")].append(panel.index[panel["group"].eq("D")])
    inverse = order.get_indexer(sample.index)
    assert (inverse >= 0).all()
    grid = {period: np.concatenate([grids[group, period] for group in ("N", "D")])
            for period in ("pre", "post")}
    del grids

    quiet = calendars(project, days)["buffer_1_days"]
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the original event calendar")
    outcomes, templates = reference_outcomes(grid, days, quiet, events)
    del grid
    y = np.column_stack((outcomes["pre"][inverse], outcomes["post"][inverse]))
    # One balanced sample for all quiet-day and reference-hour outcomes.
    rows = np.isfinite(y).all(axis=1)
    y, d = y[rows], bundle["dynamic"][rows]
    scores = paired_scores(bundle, y, d, rows, representation)
    label = "Handcrafted" if representation == "handcrafted" else "CNN-16"
    return {
        "definition": f"{label}-standardized DiD of no-signal consumption in July–December 2012 and 2013.",
        "calendar": "Reference templates from the main comparison, restricted to days at least two days from a tariff event, with a matching weekday in 2012 exactly 364 days earlier. Bank holidays and days with a non-standard number of half-hours are excluded.",
        "method": f"Five-fold cross-fitted XGBoost AIPW of both period gaps on the same {label.lower() if representation == 'handcrafted' else label} features, with their difference forming the standardized DiD.",
        "interval_method": "Tariff-stratified household bootstrap conditional on dates and fitted models.",
        "bootstrap_draws": BOOTSTRAPS,
        "households": population(d),
        "quiet_day_pairs": len(quiet),
        "quiet_2013_dates": quiet.strftime("%Y-%m-%d").tolist(),
        "event_templates": templates,
        "results": summarize(scores, d),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fold-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representation", choices=("cnn16", "handcrafted"), default="cnn16")
    args = parser.parse_args()
    with np.load(args.fold_inputs) as bundle:
        result = run(args.project, bundle, args.representation)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
