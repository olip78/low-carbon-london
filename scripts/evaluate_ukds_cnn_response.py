"""Replace only the hand-built history profile in the SB response forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import tensorflow as tf

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_cnn_representation import WINDOWS, fit_encoder, prepare_2012, read_history
from evaluate_ukds_event_ate import END, HALF_HOUR, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_sb_event_prediction import KINDS, event_record
from evaluate_ukds_sb_prediction_timing import CALENDAR, TIMING, predict
from read_peak_profiles import evaluate as read_profiles


def run(project, cache, residual=False):
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    ids, days, history = read_history(cache)
    profiles, november, counts, _, _, usable = prepare_2012(history, days)
    keep = np.flatnonzero(usable)
    ids, profiles, november, counts = ids[keep], profiles[keep], november[keep], counts[keep]
    del history
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/sb-prediction-timing.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    readings = measure(project, dates, events)
    frame, manual, survey, _, _, _ = household_features(project, outcomes(readings, events))
    dynamic = frame.loc[frame.index.str.startswith("D") & frame.index.isin(ids)]
    lookup = ids.get_indexer(dynamic.index)
    controls = np.flatnonzero(ids.str.startswith("N"))
    survey_columns = [*survey, "has_selected_survey_response"]
    full = dynamic[[*manual, *survey_columns]]
    folds = KFold(n_splits=2, shuffle=True, random_state=SEED)
    baseline = profiles[:, :, :, 0].reshape(len(ids), 2, WINDOWS, 3).sum(axis=3) if residual else None
    extra_profiles = []
    for fold, (train, test) in enumerate(folds.split(full), start=1):
        fit_homes = np.concatenate((controls, lookup[train]))
        if np.intersect1d(fit_homes, lookup[test]).size:
            raise ValueError("Encoder has access to a held-out household")
        embedding, _ = fit_encoder(profiles, november, counts, fit_homes, lookup[test], fold, baseline=baseline)
        extra_profiles.append((embedding["train"][len(controls):], embedding["test"]))
    print(f"Finished encoder training for {len(dynamic)} dynamic households.", flush=True)

    buckets = {kind: [] for kind in KINDS}
    for event, (meta, delta) in zip(events, iter_event_outcomes(readings.loc[:, dynamic.index], events), strict=True):
        if meta["kind"] in buckets:
            buckets[meta["kind"]].append((event_record(meta, event), delta[0]))
    results = {}
    for kind, rows in buckets.items():
        rows.sort(key=lambda entry: entry[0]["start_local"])
        records, deltas = zip(*rows, strict=True)
        results[kind] = {"events": len(records), **predict(records, np.asarray(deltas), full,
                                                          extra_profiles=extra_profiles, survey=dynamic[survey_columns])}
        if len(dynamic) == reference["dynamic_households"]:
            for name, values in reference["results"][kind]["scores"].items():
                for segment, metrics in values.items():
                    for metric, old in metrics.items():
                        np.testing.assert_allclose(results[kind]["scores"][name][segment][metric], old, atol=1e-8)
        print(f"Completed crossed validation for {kind}.", flush=True)
    return {"dynamic_households": len(dynamic), "control_households_for_pretraining": len(controls),
            "event_features": [*CALENDAR, *TIMING], "survey_features_in_both_models": survey_columns,
            "embedding": {"dimensions": 64, "history": "July–October 2012", "training_targets": "November 2012",
                          "residual_against_history_mean": residual},
            "validation": reference["validation"], "outcome": reference["outcome"], "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if not all((args.cache / file).exists() for file in ("flat.npz", "dynamic.npz")):
        read_profiles(args.project, args.cache)
    result = run(args.project, args.cache, args.residual)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
