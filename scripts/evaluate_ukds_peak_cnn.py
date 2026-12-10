"""Compare a daily CNN with the Low Carbon London A3 baseline on high-price windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from build_ukds_daily_features import HOLIDAYS as HOLIDAYS_2012
from evaluate_ukds_sb_event_prediction import HOLIDAYS
from read_peak_profiles import evaluate as read_profiles


SEED = 42
CUTOFF = "2013-08-01"
EPOCHS = 12
STEPS_PER_EPOCH = 160
LAMBDA = .5
KINDS = ("sb_high", "cm")


def calendar_features(days):
    holiday = days.isin(HOLIDAYS)
    phase = 2 * np.pi * (days.dayofyear.to_numpy() - 1) / 365
    return np.column_stack((np.sin(phase), np.cos(phase), np.eye(7)[days.dayofweek], holiday)).astype(np.float32)


def history_profiles(history, days):
    weekend = (days.dayofweek >= 5) | days.isin(pd.to_datetime(HOLIDAYS_2012))
    clean = np.where(np.isfinite(history).all(axis=2)[:, :, None], history, np.nan)
    return np.stack([np.stack((np.nanmean(clean[:, mask], axis=1), np.nanstd(clean[:, mask], axis=1)), axis=-1)
                     for mask in (~weekend, weekend)], axis=1)


def cnn(context_width):
    profiles = tf.keras.Input((48, 3))
    context = tf.keras.Input((context_width,))
    channels = [profiles]
    for width in (3, 7, 13):
        channels.append(tf.keras.layers.Conv1D(8, width, padding="same", activation="relu")(profiles))
    dense = tf.keras.layers.Dense(16, activation="relu")(context)
    temporal = tf.keras.layers.Concatenate()([*channels, tf.keras.layers.RepeatVector(48)(dense)])
    temporal = tf.keras.layers.Conv1D(16, 3, padding="same", activation="relu")(temporal)
    forecast = tf.keras.layers.Conv1D(1, 1, kernel_initializer="zeros")(temporal)
    baseline = profiles[:, :, :1]
    output = tf.keras.layers.ReLU()(baseline + forecast)
    return tf.keras.Model((profiles, context), output[:, :, 0])


def linear_a3(history, history_days, past_load, days, present_load):
    """Fit the A3 hour-of-week intercepts and shared time-series slopes per household."""
    n = len(history)
    cal_dates = history_days.repeat(48)
    pred_dates = days.repeat(48)
    hour = np.tile(np.arange(48) // 2, len(history_days)) + 24 * cal_dates.dayofweek.to_numpy()
    future_hour = np.tile(np.arange(48) // 2, len(days)) + 24 * pred_dates.dayofweek.to_numpy()
    linear_t = (cal_dates - history_days[0]).days.to_numpy() / 365 + np.tile(np.arange(48), len(history_days)) / (48 * 365)
    future_t = (pred_dates - history_days[0]).days.to_numpy() / 365 + np.tile(np.arange(48), len(days)) / (48 * 365)
    x = np.column_stack((past_load.ravel(), linear_t))
    query = np.column_stack((present_load.ravel(), future_t))
    result = np.empty((n, len(days), 48), dtype=np.float32)
    for i, series in enumerate(history):
        values = series.ravel()
        mask = np.isfinite(values)
        h = hour[mask]
        count = np.maximum(1, np.bincount(h, minlength=168))
        means = np.column_stack([np.bincount(h, weights=column[mask], minlength=168) / count for column in (*x.T, values)])
        centered_x = x[mask] - means[h, :2]
        centered_y = values[mask] - means[h, 2]
        coef = np.linalg.lstsq(centered_x, centered_y, rcond=None)[0]
        intercepts = means[:, 2] - means[:, :2] @ coef
        result[i] = (query @ coef + intercepts[future_hour]).reshape(len(days), 48)
    return result


def calibrate_cnn(predicted, observed, quiet):
    """Fit a separate intercept and slope for each household on early quiet days."""
    x = predicted[:, quiet].reshape(len(predicted), -1).astype(float)
    y = observed[:, quiet].reshape(len(observed), -1).astype(float)
    mean_x, mean_y = x.mean(axis=1), y.mean(axis=1)
    centered_x = x - mean_x[:, None]
    denominator = np.square(centered_x).sum(axis=1)
    slope = np.divide((centered_x * (y - mean_y[:, None])).sum(axis=1), denominator,
                      out=np.zeros_like(denominator), where=denominator > 0)
    intercept = mean_y - slope * mean_x
    calibrated = intercept[:, None, None] + slope[:, None, None] * predicted
    np.testing.assert_allclose(calibrated[:, quiet].mean(axis=(1, 2)), mean_y, atol=1e-8)
    return np.maximum(calibrated, 0).astype(np.float32), {
        "slope_p05_p50_p95": np.quantile(slope, [.05, .5, .95]).tolist(),
        "intercept_p05_p50_p95_kwh": np.quantile(intercept, [.05, .5, .95]).tolist(),
    }


def event_windows(events, days):
    positions = {date.strftime("%Y-%m-%d"): i for i, date in enumerate(days)}
    for event in events:
        unique = list(dict.fromkeys(day for day, _ in event["slots"]))
        # A fixed 48-slot model excludes the clock-change days explicitly.
        if any(day not in positions for day in unique):
            raise ValueError(f"Event touches a clock-change day: {event['day']}")
        mask = np.zeros((len(unique), 48), dtype=bool)
        for day, slot in event["slots"]:
            mask[unique.index(day), slot] = True
        yield event, np.array([positions[date] for date in unique]), mask


def a3_calibrated(history, observed, history_days, days, past_load, present_load, quiet):
    calibration = np.concatenate((history, observed[:, quiet]), axis=1)
    calibration_days = history_days.append(days[quiet])
    donor_load = np.concatenate((past_load, present_load[quiet]))
    return linear_a3(calibration, calibration_days, donor_load, days, present_load)


def scores(predictions, observed, events):
    result = {}
    for kind in KINDS:
        selected = [(event, positions, mask) for event, positions, mask in events if event["kind"] == kind]
        errors = np.column_stack([(predictions[:, positions] - observed[:, positions])[:, mask].sum(axis=1)
                                  for _, positions, mask in selected])
        durations = np.array([mask.sum() / 2 for _, _, mask in selected])
        result[kind] = {"events": len(selected), "mae_kwh": float(np.abs(errors).mean()),
                        "rmse_kwh": float(np.sqrt(np.mean(errors**2))),
                        "mae_per_hour": float(np.mean(np.abs(errors) / durations)),
                        "bias_kwh": float(errors.mean()),
                        "event_mean_mae_kwh": float(np.abs(errors.mean(axis=0)).mean()),
                        "observed_minus_predicted_kwh": float(-errors.mean()),
                        "event_errors": {event["day"]: float(errors[:, j].mean())
                                         for j, (event, _, _) in enumerate(selected)}}
    return result


def transfer_summary(comparison):
    return {kind: {"events": row["events"],
                   "observed_minus_predicted_kwh": row["observed_minus_predicted_kwh"],
                   "by_event_kwh": {day: -error for day, error in row["event_errors"].items()}}
            for kind, row in comparison.items()}


def run(cache):
    tf.keras.utils.set_random_seed(SEED)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    rng = np.random.default_rng(SEED)
    with np.load(cache / "flat.npz") as bundle:
        history, y = bundle["history"], bundle["outcomes"]
        history_days, days = pd.DatetimeIndex(bundle["history_days"]), pd.DatetimeIndex(bundle["days"])
    with np.load(cache / "dynamic.npz") as bundle:
        dynamic_history, dynamic_y = bundle["history"], bundle["outcomes"]
        if not days.equals(pd.DatetimeIndex(bundle["days"])):
            raise ValueError("Flat and dynamic groups use different calendars")

    calendar = json.loads((cache / "peak-calendar.json").read_text())
    cutoff = pd.Timestamp(CUTOFF)
    early_days = np.flatnonzero(days < cutoff)
    windows = list(event_windows(calendar["events"], days))
    early = [item for item in windows if (days[item[1]] < cutoff).all()]
    late = [item for item in windows if (days[item[1]] >= cutoff).all()]
    if len(early) + len(late) != len(windows):
        raise ValueError("An event straddles the cutoff")
    donors, train, test = np.split(rng.permutation(len(y)), [len(y) // 5, len(y) * 4 // 5])
    present_load = y[donors].mean(axis=0)
    past_load = np.nanmean(history[donors], axis=0)
    if not np.isfinite(past_load).all():
        raise ValueError("Missing historical donor aggregate")
    static = history_profiles(history, history_days)
    dynamic_static = history_profiles(dynamic_history, history_days)
    weekend = ((days.dayofweek >= 5) | days.isin(HOLIDAYS)).astype(int)
    calendar_x = calendar_features(days)
    scale = float(y[train][:, early_days].mean())
    model = cnn(calendar_x.shape[1] + 1)
    optimiser = tf.keras.optimizers.legacy.Adam(.001)

    def inputs(profiles, homes, dates):
        hist = profiles[homes, weekend[dates]]
        sequence = np.concatenate((hist, present_load[dates, :, None]), axis=2) / scale
        context = np.column_stack((calendar_x[dates], np.log1p(hist[:, :, 0].sum(axis=1))))
        return sequence.astype(np.float32), context.astype(np.float32)

    @tf.function(input_signature=(
        tf.TensorSpec((None, 48, 3), tf.float32), tf.TensorSpec((None, 11), tf.float32),
        tf.TensorSpec((None, 48), tf.float32), tf.TensorSpec((None, 48, 3), tf.float32),
        tf.TensorSpec((None, 11), tf.float32), tf.TensorSpec((None, 48), tf.float32),
        tf.TensorSpec((None, 48), tf.float32), tf.TensorSpec((), tf.int32),
    ))
    def update(daily_x, daily_c, daily_y, event_x, event_c, event_y, mask, n_days):
        with tf.GradientTape() as tape:
            prediction = model((daily_x, daily_c), training=True)
            profile_loss = tf.reduce_mean(tf.square(prediction - daily_y))
            event_prediction = model((event_x, event_c), training=True)
            error = tf.reshape((event_prediction - event_y) * mask, (-1, n_days, 48))
            mask = tf.reshape(mask, (-1, n_days, 48))
            mean_error = tf.reduce_sum(error, axis=(1, 2)) / tf.reduce_sum(mask, axis=(1, 2))
            loss = profile_loss + LAMBDA * tf.reduce_mean(tf.square(mean_error))
        optimiser.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
        return loss

    for epoch in range(EPOCHS):
        losses = []
        for _ in range(STEPS_PER_EPOCH):
            homes = rng.choice(train, 256)
            day = rng.choice(early_days, len(homes))
            _, window_days, mask = early[rng.integers(len(early))]
            event_homes = np.repeat(rng.choice(train, 64), len(window_days))
            event_days = np.tile(window_days, 64)
            losses.append(float(update(*inputs(static, homes, day), y[homes, day] / scale,
                                       *inputs(static, event_homes, event_days), y[event_homes, event_days] / scale,
                                       np.tile(mask, (64, 1)).astype(np.float32), len(window_days))))
        print(f"Epoch {epoch + 1}/{EPOCHS}, loss {np.mean(losses):.4f}", flush=True)

    def forecast(profiles, ids):
        homes = np.repeat(ids, len(days))
        dates = np.tile(np.arange(len(days)), len(ids))
        batches = [model(inputs(profiles, homes[i:i + 1024], dates[i:i + 1024]), training=False).numpy()
                   for i in range(0, len(homes), 1024)]
        return np.concatenate(batches).reshape(len(ids), len(days), 48) * scale

    observed = y[test]
    signals = pd.DatetimeIndex(calendar["signal_days"])
    quiet = (days < cutoff) & ~days.isin(signals) & ~(days + pd.Timedelta(days=1)).isin(signals)
    weekend_profile = static[test][..., 0][:, weekend, :]
    control_prediction = forecast(static, test)
    control_calibrated, control_calibration = calibrate_cnn(control_prediction, observed, quiet)
    validation = {
        "historical_profile": scores(weekend_profile, observed, late),
        "a3_linear": scores(linear_a3(history[test], history_days, past_load, days, present_load), observed, late),
        "a3_early_quiet": scores(a3_calibrated(history[test], observed, history_days, days, past_load,
                                               present_load, quiet), observed, late),
        "cnn": scores(control_prediction, observed, late),
        "cnn_affine": scores(control_calibrated, observed, late),
    }
    dynamic_ids = np.arange(len(dynamic_y))
    dynamic_prediction = forecast(dynamic_static, dynamic_ids)
    dynamic_calibrated, dynamic_calibration = calibrate_cnn(dynamic_prediction, dynamic_y, quiet)
    transfer = {
        "a3_linear": scores(linear_a3(dynamic_history, history_days, past_load, days, present_load), dynamic_y, late),
        "a3_early_quiet": scores(a3_calibrated(dynamic_history, dynamic_y, history_days, days, past_load,
                                               present_load, quiet), dynamic_y, late),
        "cnn": scores(dynamic_prediction, dynamic_y, late),
        "cnn_affine": scores(dynamic_calibrated, dynamic_y, late),
    }
    return {"cutoff": CUTOFF, "households": {"donor_flat": len(donors), "train_flat": len(train),
                                             "test_flat": len(test), "dynamic": len(dynamic_ids)},
            "train_events": {kind: sum(meta["kind"] == kind for meta, _, _ in early) for kind in KINDS},
            "test_events": {kind: sum(meta["kind"] == kind for meta, _, _ in late) for kind in KINDS},
            "a3_calibration": "Per-home fit on July–December 2012 meter readings; reference load from disjoint donor controls",
            "a3_early_quiet_calibration": "2012 history plus pre-cutoff 2013 days, excluding signal days and their preceding days",
            "cnn_affine_calibration": {"quiet_days": int(quiet.sum()),
                                       "formula": "Per-home intercept and slope of actual on CNN forecast; nonnegative prediction",
                                       "control": control_calibration, "dynamic": dynamic_calibration},
            "model": {"epochs": EPOCHS, "steps_per_epoch": STEPS_PER_EPOCH, "window_loss_weight": LAMBDA, "seed": SEED},
            "held_out_controls": validation, "dynamic_transfer": {name: transfer_summary(result) for name, result in transfer.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if not all((args.cache / file).exists() for file in ("flat.npz", "dynamic.npz", "peak-calendar.json")):
        read_profiles(args.project, args.cache)
    result = run(args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
