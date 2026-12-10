"""Estimate AIPW and TMLE with cross-fitted household representations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf

from evaluate_ukds_ate_report import boosted_fold, household_features
from evaluate_ukds_cnn_representation import NAMES, fit_encoder, prepare_2012, read_history
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, METHODS, POOLED, SEED, START, interval
from evaluate_ukds_event_ate_benchmark import compare, propensity_diagnostics
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_sb_uplift import OUTER_FOLDS
from read_peak_profiles import evaluate as read_profiles


def evaluate(project, cache):
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    ids, days, history = read_history(cache)
    profiles, november, counts, _, _, usable = prepare_2012(history, days)
    del history
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    reference = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != reference["used_events"] or excluded != reference["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    frame, manual, _, _, _, _ = household_features(project, outcomes(measure(project, dates, events), events))
    frame = frame.loc[frame.index.intersection(ids[usable])]
    lookup = ids.get_indexer(frame.index)
    profiles, november, counts = (values[lookup] for values in (profiles, november, counts))
    d = frame.index.str.startswith("D")
    households = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    uplift = json.loads((project / "output/eda/cnn-household-representation.json").read_text())
    if households != uplift["households"]:
        raise ValueError("Sample differs from the uplift experiment")
    raw = pd.DataFrame(profiles.reshape(len(frame), -1), index=frame.index)
    x = frame[manual]
    y = frame[list(POOLED)].to_numpy()

    fitted = {name: (np.full_like(y, np.nan), np.full_like(y, np.nan), np.full(len(y), np.nan)) for name in NAMES}
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for i, (train, test) in enumerate(outer.split(x, d), start=1):
        embedding, _ = fit_encoder(profiles, november, counts, train, test, i)
        features = {"cnn_64": (pd.DataFrame(embedding["train"]), pd.DataFrame(embedding["test"])),
                    "raw_profiles": (raw.iloc[train], raw.iloc[test]), "manual_206": (x.iloc[train], x.iloc[test])}
        for name, (fit_x, query_x) in features.items():
            for destination, values in zip(fitted[name], boosted_fold(fit_x, y[train], d[train], query_x), strict=True):
                destination[test] = values
        print(f"Completed household fold {i}/{OUTER_FOLDS}", flush=True)

    if not all(np.isfinite(value).all() for fit in fitted.values() for value in fit):
        raise ValueError("Missing out-of-fold nuisance predictions")
    raw_point, raw_draws, adjusted, draws = compare(y, d, list(fitted.values()))
    result = {}
    baseline = NAMES.index("manual_206")
    for j, outcome in enumerate(POOLED):
        result[outcome] = {"unadjusted": interval(raw_point[j], raw_draws[:, j]), "models": {}, "cnn_minus_manual": {}}
        for k, name in enumerate(NAMES):
            result[outcome]["models"][name] = {
                method: interval(adjusted[k, i, j], draws[:, k, i, j])
                for i, method in enumerate(METHODS) if method in ("aipw", "tmle")}
        for i, method in enumerate(METHODS):
            if method in ("aipw", "tmle"):
                result[outcome]["cnn_minus_manual"][method] = interval(
                    adjusted[0, i, j] - adjusted[baseline, i, j], draws[:, 0, i, j] - draws[:, baseline, i, j])
    return {"households": households, "encoder": uplift["encoder"], "folds": OUTER_FOLDS,
            "bootstrap_draws": BOOTSTRAPS, "seed": SEED,
            "interval_method": "Paired tariff-stratified household bootstrap conditional on the observed calendar and nuisance fits",
            "propensity": {name: propensity_diagnostics(fit[2], d) for name, fit in fitted.items()},
            "outcomes": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if not all((args.cache / file).exists() for file in ("flat.npz", "dynamic.npz")):
        read_profiles(args.project, args.cache)
    result = evaluate(args.project, args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
