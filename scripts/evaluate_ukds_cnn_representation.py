"""Learn a 2012 household representation and assess it on 2013 signals."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_cm_uplift import CUTOFF as CM_CUTOFF
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, POOLED, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import DIRECTION, dr_scores, nuisance
from evaluate_ukds_peak_cnn import history_profiles
from evaluate_ukds_sb_duration_tlearner import used_calendar_slots
from evaluate_ukds_sb_temporal_uplift import CUTOFF as SB_CUTOFF, ranks_in_fold, split_calendar
from evaluate_ukds_sb_uplift import OUTER_FOLDS, learn, validation
from read_peak_profiles import HOLIDAYS_2012, evaluate as read_profiles


DIMENSIONS = 64
WINDOWS = 16
EPOCHS = 36
NAMES = ("cnn_64", "raw_profiles", "manual_206")


def make_network(residual=False):
    profiles = tf.keras.Input((48, 4))
    weekend = tf.keras.Input((1,))
    filters = [tf.keras.layers.Conv1D(8, width, padding="same", activation="relu")(profiles)
               for width in (3, 7, 13)]
    joined = tf.keras.layers.Concatenate()(filters)
    blocks = tf.keras.layers.AveragePooling1D(3)(joined)
    embedding = tf.keras.layers.Dense(DIMENSIONS, activation="tanh", name="household_embedding")(
        tf.keras.layers.Flatten()(blocks))
    context = tf.keras.layers.Concatenate()([embedding, weekend])
    hidden = tf.keras.layers.Dense(48, activation="relu")(context)
    if residual:
        output = tf.keras.layers.Dense(WINDOWS, kernel_initializer="zeros")(hidden)
    else:
        output = tf.keras.layers.Dense(WINDOWS, activation="softplus")(hidden)
    return tf.keras.Model((profiles, weekend), output), tf.keras.Model(profiles, embedding)


def read_history(cache):
    arrays, all_ids = [], []
    for group in ("flat", "dynamic"):
        with np.load(cache / f"{group}.npz") as bundle:
            history = bundle["history"]
            days = pd.DatetimeIndex(bundle["history_days"])
            ids = bundle["ids"]
        if arrays and not days.equals(history_days):
            raise ValueError("Historical dates differ by tariff")
        history_days = days
        arrays.append(history)
        all_ids.extend(ids)
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Repeated household identifier")
    return pd.Index(all_ids), history_days, np.concatenate(arrays)


def prepare_2012(history, days):
    before = days.month <= 10
    november, december = days.month == 11, days.month == 12
    weekend = np.asarray((days.dayofweek >= 5) | days.isin(pd.to_datetime(HOLIDAYS_2012)))
    historical_complete = np.isfinite(history[:, before]).all(axis=2)
    has_both_types = historical_complete[:, weekend[before]].any(axis=1) & historical_complete[:, ~weekend[before]].any(axis=1)
    profiles = np.full((len(history), 2, 48, 2), np.nan, dtype=np.float32)
    profiles[has_both_types] = history_profiles(history[has_both_types][:, before], days[before])
    daily = history.reshape(len(history), len(days), WINDOWS, 3).sum(axis=3)
    # A complete day provides all 16 targets. Weighting each day-type mean by
    # its count gives the same squared-error gradient as training on each day.
    means, counts = [], []
    for day_type in (~weekend, weekend):
        selected = daily[:, november & day_type]
        valid = np.isfinite(selected).all(axis=2)
        totals = np.where(valid[:, :, None], selected, 0).sum(axis=1)
        n_days = valid.sum(axis=1)
        means.append(totals / np.maximum(n_days[:, None], 1))
        counts.append(n_days)
    valid = np.isfinite(profiles).all(axis=(1, 2, 3)) & (np.sum(counts, axis=0) > 0)
    return profiles, np.stack(means, axis=1), np.stack(counts, axis=1), daily[:, december], weekend[december], valid


def fit_encoder(profiles, targets, counts, train, test, fold, *, baseline=None, window_scales=()):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED + fold)
    rng = np.random.default_rng(SEED + fold)
    scale = float(profiles[train, :, :, 0].mean())
    model, encoder = make_network(residual=baseline is not None)
    if baseline is not None:
        targets = targets - baseline
    optimiser = tf.keras.optimizers.legacy.Adam(.002)

    @tf.function(input_signature=(
        tf.TensorSpec((None, 48, 4), tf.float32), tf.TensorSpec((None, 1), tf.float32),
        tf.TensorSpec((None, WINDOWS), tf.float32), tf.TensorSpec((None,), tf.float32),
    ))
    def update(x, day_type, target, weights):
        with tf.GradientTape() as tape:
            error = model((x, day_type), training=True) - target
            losses = [tf.reduce_mean(tf.square(error), axis=1)]
            for width in window_scales:
                windows = tf.signal.frame(error, frame_length=width, frame_step=1, axis=1)
                losses.append(tf.reduce_mean(tf.square(tf.reduce_mean(windows, axis=-1)), axis=1))
            mean_loss = tf.add_n(losses) / len(losses)
            loss = tf.reduce_sum(mean_loss * weights) / tf.reduce_sum(weights)
        optimiser.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))

    channels = (profiles.transpose(0, 2, 1, 3).reshape(len(profiles), 48, 4) / scale).astype(np.float32)
    homes, day_types = np.nonzero(counts > 0)
    eligible = np.flatnonzero(np.isin(homes, train))
    for _ in range(EPOCHS):
        shuffled = rng.permutation(eligible)
        for i in range(0, len(shuffled), 128):
            h, day = homes[shuffled[i:i+128]], day_types[shuffled[i:i+128]]
            update(channels[h], day[:, None].astype(np.float32), (targets[h, day] / (3 * scale)).astype(np.float32),
                   counts[h, day].astype(np.float32))
    features = {key: encoder(channels[positions], training=False).numpy()
                for key, positions in (("train", train), ("test", test))}
    december = np.stack([model((channels[test], np.full((len(test), 1), day_type, dtype=np.float32)),
                               training=False).numpy() * (3 * scale) for day_type in (0, 1)], axis=1)
    if baseline is not None:
        december = np.maximum(0, december + baseline[test])
    return features, december


def target_matrix(events, responses, sb, cm):
    columns = [[responses[i][0] for i in sb if events[i][0]["kind"] == kind] for kind in ("sb_high", "sb_low")]
    columns.extend([[responses[i][j] for i in cm] for j in (0, 3)])
    return np.column_stack([np.mean(values, axis=0) for values in columns])


def forecast_metrics(prediction, actual):
    valid = np.isfinite(actual).all(axis=2)
    error = (prediction - actual)[valid]
    variance = np.square(actual[valid] - actual[valid].mean()).sum()
    return {"household_days": int(valid.sum()), "mae_kwh": float(np.abs(error).mean()),
            "rmse_kwh": float(np.sqrt(np.square(error).mean())), "r2": float(1 - np.square(error).sum() / variance)}


def run(project, cache):
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    ids, days, history = read_history(cache)
    profiles, november, counts, december, weekend, usable = prepare_2012(history, days)
    del history

    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    readings = measure(project, dates, events)
    frame, manual, _, _, _, _ = household_features(project, outcomes(readings, events))
    covered = frame.index.intersection(ids[usable])
    frame = frame.loc[covered]
    lookup = ids.get_indexer(frame.index)
    profiles, november, counts, december = (values[lookup] for values in (profiles, november, counts, december))
    d = frame.index.str.startswith("D")
    raw = pd.DataFrame(profiles.reshape(len(frame), -1), index=frame.index)
    x = frame[manual]
    y = frame[list(POOLED)].to_numpy()

    responses = [delta for _, delta in iter_event_outcomes(readings.loc[:, frame.index], events)]
    sb_early, sb_late, _ = split_calendar(events, SB_CUTOFF)
    cm = [i for i, event in enumerate(events) if event[0]["kind"] == "cm"]
    cm_early = [i for i in cm if events[i][0]["day"] < CM_CUTOFF]
    cm_late = [i for i in cm if events[i][0]["day"] >= CM_CUTOFF]
    if set().union(*(used_calendar_slots(events[i]) for i in cm_early)) & set().union(
            *(used_calendar_slots(events[i]) for i in cm_late)):
        raise ValueError("Overlapping early and late CM windows")
    targets = {"full": (y, y), "late": (target_matrix(events, responses, sb_early, cm_early),
                                        target_matrix(events, responses, sb_late, cm_late))}
    rankings = {period: {name: np.full_like(y, np.nan) for name in NAMES} for period in targets}
    predictions = {period: {name: np.full_like(y, np.nan) for name in NAMES} for period in targets}
    scores = {period: np.full_like(y, np.nan) for period in targets}
    december_pred = np.full((len(y), 2, WINDOWS), np.nan)
    tie = np.random.default_rng(SEED).permutation(len(y))
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for i, (train, test) in enumerate(outer.split(x, d), start=1):
        embedding, december_pred[test] = fit_encoder(profiles, november, counts, train, test, i)
        features = {"cnn_64": (pd.DataFrame(embedding["train"]), pd.DataFrame(embedding["test"])),
                    "raw_profiles": (raw.iloc[train], raw.iloc[test]), "manual_206": (x.iloc[train], x.iloc[test])}
        for period, (train_y, test_y) in targets.items():
            fit = nuisance(x.iloc[train], test_y[train], d[train], x.iloc[test])
            scores[period][test] = dr_scores(test_y[test], d[test], fit)
            for name, (fit_x, query_x) in features.items():
                propensity = nuisance(fit_x, train_y[train], d[train], query_x)[2]
                effect = learn(fit_x, train_y[train], d[train], query_x, propensity, x_only=True)["x_learner"]
                predictions[period][name][test] = effect
                rankings[period][name][test] = ranks_in_fold(effect * DIRECTION, tie[test])
        print(f"Completed household fold {i}/{OUTER_FOLDS}", flush=True)

    outputs = [december_pred, *scores.values(),
               *(value for periods in (rankings, predictions) for models in periods.values() for value in models.values())]
    if not all(np.isfinite(values).all() for values in outputs):
        raise ValueError("Missing out-of-fold predictions or rankings")

    result = {period: validation(scores[period], rankings[period], predictions[period], d, tie,
                                 outcome_names=POOLED, direction=DIRECTION,
                                 paired_models=(("cnn_64", "raw_profiles"), ("cnn_64", "manual_206")))
              for period in targets}
    baseline = profiles[:, :, :, 0].reshape(len(y), 2, WINDOWS, 3).sum(axis=3)
    weekend = weekend.astype(int)
    return {"households": {"dynamic": int(d.sum()), "flat": int((~d).sum())},
            "encoder": {"input_period": "July–October 2012", "training_targets": "November 2012",
                        "test_targets": "December 2012", "dimensions": DIMENSIONS,
                        "window_hours": 1.5, "output_windows": WINDOWS, "epochs": EPOCHS,
                        "survey": False, "seed": SEED},
            "household_folds": OUTER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
            "aipw_evaluation_features": "Common cross-fitted scores using 206 pre-trial manual features",
            "temporal_cutoffs": {"sb": SB_CUTOFF, "cm": CM_CUTOFF},
            "december_forecast": {"cnn_64": forecast_metrics(december_pred[:, weekend], december),
                                  "history_mean": forecast_metrics(baseline[:, weekend], december)},
            "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if not all((args.cache / file).exists() for file in ("flat.npz", "dynamic.npz")):
        read_profiles(args.project, args.cache)
    result = run(args.project, args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
