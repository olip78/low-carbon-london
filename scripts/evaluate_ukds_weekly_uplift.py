"""Measure the incremental targeting value of eight weekly CNN features."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import tensorflow as tf

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_temporal_uplift import CUTOFF, KINDS, average_by_kind, event_summary, ranks_in_fold, split_calendar
from evaluate_ukds_sb_uplift import DIRECTION, OUTER_FOLDS, learn, validation
from evaluate_ukds_weekly_embedding import fit_profile_model, prepare_weeks


MODEL_NAMES = ("weekly_mean", "manual", "cnn8", "manual_plus_cnn8")
COMPARISONS = (("cnn8", "manual"), ("manual_plus_cnn8", "manual"), ("cnn8", "weekly_mean"))


def run(project, cache, *, extra_profiles=None, extra_names=()):
    profiles, past_y, past_dev_y, _, _, ids, _ = prepare_weeks(cache)
    print(f"Prepared weekly profiles for {len(ids)} households.", flush=True)
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    early, late, purged = split_calendar(events, CUTOFF)
    readings = measure(project, dates, events)
    frame, manual, survey, _, _, _ = household_features(project, outcomes(readings, events))
    index = pd.Index(ids)
    frame = frame.loc[frame.index.intersection(index)]
    positions = index.get_indexer(frame.index)
    profiles, past_y, past_dev_y = (values[positions] for values in (profiles, past_y, past_dev_y))
    d = frame.index.str.startswith("D")
    questionnaire = [*survey, "has_selected_survey_response"]
    survey_x = frame[questionnaire]
    manual_x = frame[manual + questionnaire]
    simple_x = survey_x.join(pd.DataFrame(profiles[..., 0], index=frame.index).add_prefix("weekly_mean_"))

    kinds = np.array([event[0]["kind"] for event in events])
    deltas = np.column_stack([delta[0] for _, delta in iter_event_outcomes(readings.loc[:, frame.index], events)])
    sb = np.flatnonzero(np.isin(kinds, KINDS))
    full_y, early_y, late_y = (average_by_kind(deltas[:, selection], kinds[selection])
                                for selection in (sb, early, late))
    del readings, deltas
    targets = {"full": (full_y, full_y), "late": (early_y, late_y)}
    names = (*MODEL_NAMES, *extra_names)
    scores = {period: np.full_like(full_y, np.nan) for period in targets}
    rankings = {period: {name: np.full_like(full_y, np.nan) for name in names} for period in targets}
    predictions = {period: {name: np.full_like(full_y, np.nan) for name in names} for period in targets}
    tie = np.random.default_rng(SEED).permutation(len(d))
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    epochs = []
    print(f"Comparing models on {len(d)} matched households.", flush=True)
    for fold, (train, test) in enumerate(outer.split(manual_x, d), start=1):
        fit, dev = train_test_split(train, test_size=.20, random_state=SEED, stratify=d[train])
        model, scale, epoch = fit_profile_model(8, SEED, profiles, past_y, past_dev_y, fit, dev)
        epochs.append(epoch)
        encoder = tf.keras.Model(model.input, model.get_layer("household_embedding").output)
        embedding = pd.DataFrame(encoder(profiles / scale, training=False).numpy(), index=frame.index).add_prefix("cnn_")
        variants = {
            "weekly_mean": simple_x,
            "manual": manual_x,
            "cnn8": survey_x.join(embedding),
            "manual_plus_cnn8": manual_x.join(embedding),
        }
        if extra_profiles is not None:
            extra = extra_profiles(frame.index, train, test, fold)
            if set(extra) != set(extra_names):
                raise ValueError("Unexpected extra feature sets")
            variants.update({name: survey_x.join(values) for name, values in extra.items()})
        for period, (train_y, test_y) in targets.items():
            reference = nuisance(manual_x.iloc[train], test_y[train], d[train], manual_x.iloc[test])
            scores[period][test] = dr_scores(test_y[test], d[test], reference)
            for name, x in variants.items():
                propensity = (reference[2] if name == "manual" else
                              nuisance(x.iloc[train], train_y[train], d[train], x.iloc[test])[2])
                effect = learn(x.iloc[train], train_y[train], d[train], x.iloc[test], propensity,
                               x_only=True)["x_learner"]
                predictions[period][name][test] = effect
                rankings[period][name][test] = ranks_in_fold(effect * DIRECTION, tie[test])
        print(f"Completed household fold {fold}/{OUTER_FOLDS}.", flush=True)

    for period in targets:
        arrays = (scores[period], *predictions[period].values(), *rankings[period].values())
        if not all(np.isfinite(values).all() for values in arrays):
            raise ValueError("Missing out-of-fold scores, predictions or rankings")
    comparisons = (*COMPARISONS, *((name, baseline) for name in extra_names
                                    for baseline in ("manual", "cnn8", "weekly_mean")))
    return {
        "households": {"dynamic": int(d.sum()), "flat": int((~d).sum())},
        "features": {"weekly_mean": profiles.shape[1], "manual": len(manual), "cnn8": 8,
                     "manual_plus_cnn8": len(manual) + 8, "common_questionnaire": len(questionnaire)},
        "encoder": {"input": "July–August 2012 weekly means and standard deviations",
                    "target": "September–October 2012 residuals against the historical mean",
                    "early_stopping": "November 2012 residuals in held-out training-fold households",
                    "epochs_by_household_fold": epochs},
        "cutoff_local": CUTOFF,
        "calendar": {"full": event_summary(events, sb), "early": event_summary(events, early),
                     "late": event_summary(events, late), "purged": event_summary(events, purged)},
        "household_folds": OUTER_FOLDS,
        "bootstrap_draws": BOOTSTRAPS,
        "interval_method": "Paired household bootstrap with fixed rankings and AIPW scores, conditional on events",
        "evaluation_scores": "Common cross-fitted AIPW using manual features and questionnaire",
        "results": {period: validation(scores[period], rankings[period], predictions[period], d, tie,
                                       paired_models=comparisons) for period in targets},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    result = run(args.project, args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
