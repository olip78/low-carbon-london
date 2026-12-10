"""Forecast a week from the preceding two, with and without a separate household encoder."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import tensorflow as tf

from evaluate_ukds_event_ate import SEED
from evaluate_ukds_representation_retrieval import summarize
from evaluate_ukds_weekly_embedding import load_weeks
from prepare_ukds_uplift_embedding import prepare


HOURS = 168
PROFILE_WEEKS = 13
WIDTHS = (8, 16, 32)
MODELS = ("last_week", "two_week_mean", "historical_mean", "recent_cnn", "recent_cnn8", "recent_cnn16",
          "recent_cnn32", "recent_manual")


def lags(dates, targets):
    positions = {date: i for i, date in enumerate(dates)}
    candidates = []
    for index in targets:
        previous = [positions.get(dates[index] - np.timedelta64(7 * lag, "D")) for lag in (2, 1)]
        if all(value is not None for value in previous):
            candidates.append((*previous, index))
    return np.asarray(candidates, dtype=int).reshape(-1, 3)


def examples(hourly, triplets, homes):
    values = hourly[homes[:, None, None], triplets]
    where = np.isfinite(values).all(axis=(2, 3))
    household, occasion = np.where(where)
    selected = values[household, occasion]
    return homes[household], selected[:, :2].transpose(0, 2, 1), selected[:, 2]


def clock_channels():
    time = np.arange(HOURS)
    phase = 2 * np.pi * time[:, None] / np.array([24, HOURS])
    return np.column_stack((np.sin(phase), np.cos(phase))).astype(np.float32)


def build_model(width, manual_columns=0):
    recent = tf.keras.Input((HOURS, 6), name="two_recent_weeks_and_clock")
    context = tf.keras.layers.Conv1D(16, 5, padding="same", activation="relu")(recent)
    for dilation in (1, 3, 7):
        update = tf.keras.layers.Conv1D(16, 5, padding="same", dilation_rate=dilation, activation="relu")(context)
        context = tf.keras.layers.Add()([context, update])
    inputs = recent
    encoder = None
    if width:
        history = tf.keras.Input((PROFILE_WEEKS, HOURS, 2), name="three_month_history_and_mask")
        weekly = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Conv1D(8, 9, strides=3, padding="same", activation="relu")
        )(history)
        weekly = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Conv1D(8, 5, padding="same", activation="relu")
        )(weekly)
        typical = tf.keras.layers.AveragePooling2D((PROFILE_WEEKS, 1))(weekly)
        embedding = tf.keras.layers.Dense(width, activation="tanh", name="household_embedding")(
            tf.keras.layers.Flatten()(typical)
        )
        household_context = tf.keras.layers.RepeatVector(HOURS)(embedding)
        context = tf.keras.layers.Concatenate()([context, household_context])
        inputs = (recent, history)
        encoder = tf.keras.Model(history, embedding)
    if manual_columns:
        handcrafted = tf.keras.Input((manual_columns,), name="handcrafted_household_profile")
        projected = tf.keras.layers.Dense(16, activation="tanh")(handcrafted)
        context = tf.keras.layers.Concatenate()([context, tf.keras.layers.RepeatVector(HOURS)(projected)])
        inputs = (recent, handcrafted)
    hidden = tf.keras.layers.Conv1D(16, 1, activation="relu")(context)
    residual = tf.keras.layers.Conv1D(1, 1, kernel_initializer="zeros")(hidden)
    model = tf.keras.Model(inputs, tf.keras.layers.Reshape((HOURS,))(residual))
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(.001, clipnorm=1.), loss="mse")
    return model, encoder


def metrics(y, predicted):
    error = y - predicted
    return {"rmse_kwh_per_hour": float(np.sqrt(np.mean(error ** 2))),
            "mae_kwh_per_hour": float(np.mean(np.abs(error))),
            "rmse_kwh_per_3h": float(np.sqrt(np.mean(
                np.lib.stride_tricks.sliding_window_view(error, 3, axis=1).sum(axis=-1) ** 2
            )))}


def forecast_fold(hourly, historical, manual, windows, fit, dev, test, fold, reference=None, *, encoder_callback=None):
    historical_mean = np.nanmean(historical, axis=1)
    scale = float(np.nanmean(hourly[fit][:, windows["fit"].ravel()]))
    clock = clock_channels()
    fit_rows, dev_rows, test_rows = (examples(hourly, windows[period], homes)
                                     for period, homes in (("fit", fit), ("dev", dev), ("test", test)))
    test_homes, test_weeks, test_y = test_rows
    test_mean = test_weeks.mean(axis=-1)
    predictions = {
        "last_week": test_weeks[..., 1],
        "two_week_mean": test_mean,
        "historical_mean": historical_mean[test_homes],
    }
    observed = np.isfinite(historical)
    history_inputs = np.stack((np.where(observed, historical / scale, 0), observed), axis=-1).astype(np.float32)

    preprocessing = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
    manual = preprocessing.fit(manual[fit]).transform(manual).astype(np.float32)

    def inputs(rows, width, use_manual):
        homes, weeks, _ = rows
        recent = np.concatenate((weeks / scale, np.broadcast_to(clock, (len(weeks), HOURS, 4))), axis=-1)
        if use_manual:
            return recent, manual[homes]
        return (recent, history_inputs[homes]) if width else recent

    epochs, representations = {}, {}
    designs = (("recent_cnn", 0), *((f"recent_cnn{width}", width) for width in WIDTHS), ("recent_manual", 0))
    if encoder_callback is not None:
        designs = tuple(design for design in designs if design[1])
    if reference is not None:
        designs = tuple(design for design in designs if design[0] not in reference["scores"])
    for key, width in designs:
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        use_manual = key == "recent_manual"
        model, encoder = build_model(width, manual.shape[1] if use_manual else 0)
        train_residual, val_residual = ((rows[2] - rows[1].mean(axis=-1)) / scale
                                        for rows in (fit_rows, dev_rows))
        trained = model.fit(inputs(fit_rows, width, use_manual), train_residual, batch_size=128, epochs=20,
                            validation_data=(inputs(dev_rows, width, use_manual), val_residual), verbose=0,
                            callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
        epochs[key] = int(np.argmin(trained.history["val_loss"]) + 1)
        residual = model.predict(inputs(test_rows, width, use_manual), batch_size=256, verbose=0)
        predictions[key] = np.maximum(0, test_mean + scale * residual)
        if encoder is not None:
            representations[f"recentcnn{width}_{fold}"] = encoder.predict(history_inputs, batch_size=256, verbose=0)
            if encoder_callback is not None:
                encoder_callback(key, encoder, scale)
    report = {"fold": fold, "fit_household_weeks": len(fit_rows[0]),
              "test_household_weeks": len(test_homes), "test_households": len(np.unique(test_homes))}
    if reference is not None:
        assert all(report[key] == reference[key] for key in report)
    report["scores"] = {name: metrics(test_y, values) for name, values in predictions.items()}
    report["epochs"] = epochs
    if reference is not None:
        for name, values in report["scores"].items():
            if name in reference["scores"]:
                np.testing.assert_equal(values, reference["scores"][name])
        report["scores"] = {**reference["scores"], **report["scores"]}
        report["epochs"] = {**reference["epochs"], **epochs}
    if encoder_callback is None:
        assert set(report["scores"]) == set(MODELS)
    return representations, report


def evaluate(project, cache, destination, reference_directory=None):
    raw, _, dates, ids = load_weeks(cache)
    hourly = raw.reshape(len(raw), len(dates), HOURS, 2).sum(axis=-1)
    history_mask = dates < np.datetime64("2012-10-01")
    manual = summarize(raw[:, history_mask], dates[history_mask]).to_numpy()
    del raw
    assert history_mask.sum() == PROFILE_WEEKS
    target_positions = np.flatnonzero(dates >= np.datetime64("2012-10-15"))
    triplets = lags(dates, target_positions)
    targets = dates[triplets[:, -1]]
    windows = {
        "fit": triplets[targets < np.datetime64("2012-11-26")],
        "dev": triplets[targets == np.datetime64("2012-11-26")],
        "test": triplets[(targets >= np.datetime64("2012-12-01")) & (targets < np.datetime64("2012-12-24"))],
    }
    assert all(len(triplet) for triplet in windows.values())
    assert all((dates[triplet[:, 0]] >= np.datetime64("2012-10-01")).all() for triplet in windows.values())
    scores = []
    index = pd.Index(ids)
    reference = (json.loads((reference_directory / "recent-week-forecast.json").read_text())
                 if reference_directory else None)

    def extra_encoder(household_ids, fit, dev, test, fold):
        positions = index.get_indexer(household_ids)
        assert (positions >= 0).all()
        aligned = hourly[positions]
        original = reference["folds"][fold - 1] if reference else None
        reps, report = forecast_fold(aligned, aligned[:, history_mask], manual[positions],
                                     windows, fit, dev, test, fold, original)
        scores.append(report)
        print(f"Fold {fold}: {report['test_household_weeks']} December forecasts; "
              + str({name: round(row["rmse_kwh_per_hour"], 3) for name, row in report["scores"].items()}), flush=True)
        return reps

    # Keep the old 8-feature weekly encoder as a downstream benchmark.
    prepare(project, cache, destination, widths=() if reference else (8,), extra_profile_fitter=extra_encoder)
    if reference:
        # Reuse the 8- and 16-dimensional fits from the same five household folds.
        path = destination / "fold-inputs.npz"
        with np.load(path) as new, np.load(reference_directory / path.name) as old:
            payload = {key: new[key] for key in new.files}
            for fold in range(1, 6):
                for key in (f"train_{fold}", f"test_{fold}"):
                    np.testing.assert_array_equal(new[key], old[key])
                for name in ("cnn", "recentcnn8", "recentcnn16"):
                    key = f"{name}_{fold}"
                    payload[key] = old[key]
            for key in ("manual", "dynamic", "sb_y", "cm_y", "sb_early", "sb_late", "cm_early", "cm_late"):
                np.testing.assert_array_equal(new[key], old[key])
        np.savez(path, **payload)
    test_units = sum(fold["test_household_weeks"] for fold in scores)
    result = {
        "history_weeks": dates[history_mask].astype(str).tolist(),
        "target_weeks": {period: dates[triplet[:, -1]].astype(str).tolist() for period, triplet in windows.items()},
        "forecast_test_household_weeks": test_units,
        "handcrafted_forecast_features": manual.shape[1],
        "forecast_test_households": sum(fold["test_households"] for fold in scores),
        "scores": {}, "folds": scores,
        "definition": "Hourly kWh; three consecutive complete weeks; forward prediction on held-out households.",
    }
    for model in MODELS:
        result["scores"][model] = {}
        for metric in scores[0]["scores"][model]:
            exponent = 2 if metric.startswith("rmse") else 1
            moment = sum(fold["test_household_weeks"] * fold["scores"][model][metric] ** exponent for fold in scores)
            result["scores"][model][metric] = (moment / test_units) ** (1 / exponent)
    (destination / "recent-week-forecast.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    evaluate(args.project, args.cache, args.destination, args.reference)
