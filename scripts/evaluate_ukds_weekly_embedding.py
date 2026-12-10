"""Compare household embedding widths on unseen 2012 weeks and households."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf


WIDTHS = (8, 16, 32, 48, 64, 96)
SEEDS = (42, 137)
SLOTS = 7 * 48
MIN_HISTORY_WEEKS = 4


def load_weeks(cache):
    rows, labels, ids = [], [], []
    expected = np.arange(np.datetime64("2012-07-02"), np.datetime64("2012-12-31")).reshape(-1, 7)
    expected = expected[~(expected == np.datetime64("2012-10-28")).any(axis=1)]
    for tariff in ("flat", "dynamic"):
        with np.load(cache / f"{tariff}.npz") as data:
            ids.extend(data["ids"])
            dates = data["history_days"].astype("datetime64[D]")
            positions = np.searchsorted(dates, expected.ravel())
            np.testing.assert_array_equal(dates[positions], expected.ravel())
            weeks = data["history"][:, positions].reshape(-1, len(expected), SLOTS)
        weeks[~np.isfinite(weeks).all(axis=2)] = np.nan
        rows.append(weeks)
        labels.extend([tariff] * len(weeks))
    return np.concatenate(rows), np.asarray(labels), expected[:, 0], np.asarray(ids)


def model_for(width):
    profile = tf.keras.Input((SLOTS, 2))
    components = [
        tf.keras.layers.Conv1D(8, size, padding="same", activation="relu")(profile)
        for size in (3, 7, 13)
    ]
    blocks = tf.keras.layers.AveragePooling1D(3)(tf.keras.layers.Concatenate()(components))
    embedding = tf.keras.layers.Dense(width, activation="tanh", name="household_embedding")(
        tf.keras.layers.Flatten()(blocks)
    )
    hidden = tf.keras.layers.Dense(128, activation="relu")(embedding)
    result = tf.keras.layers.Dense(SLOTS, kernel_initializer="zeros")(hidden)
    model = tf.keras.Model(profile, result)
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(0.002), loss="mse", weighted_metrics=[])
    return model


def metrics(actual, forecast):
    error = actual - forecast[:, None, :]
    return {"rmse_kwh": float(np.sqrt(np.nanmean(error ** 2))),
            "mae_kwh": float(np.nanmean(np.abs(error)))}


def prepare_weeks(cache):
    weeks, tariff, dates, ids = load_weeks(cache)
    inputs = weeks[:, dates < np.datetime64("2012-09-01")]
    target = weeks[:, (dates >= np.datetime64("2012-09-01")) & (dates < np.datetime64("2012-11-01"))]
    validation = weeks[:, (dates >= np.datetime64("2012-11-01")) & (dates < np.datetime64("2012-12-01"))]
    test = weeks[:, dates >= np.datetime64("2012-12-01")]
    eligible = (
        (np.isfinite(inputs).all(axis=2).sum(axis=1) >= MIN_HISTORY_WEEKS)
        & np.isfinite(target).all(axis=2).any(axis=1)
        & np.isfinite(validation).all(axis=2).any(axis=1)
        & np.isfinite(test).all(axis=2).any(axis=1)
    )
    design = np.stack((np.nanmean(inputs[eligible], axis=1), np.nanstd(inputs[eligible], axis=1)), axis=-1)
    return design, target[eligible], validation[eligible], test[eligible], tariff[eligible], ids[eligible], dates


def fit_profile_model(width, seed, design, target, validation, train, dev):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    baseline = design[..., 0]
    scale = float(baseline[train].mean())
    target_count = np.isfinite(target[train]).all(axis=2).sum(axis=1)
    dev_count = np.isfinite(validation[dev]).all(axis=2).sum(axis=1)
    # Weighted regression on each home's mean residual has the same MSE
    # minimizer as fitting each observed target week separately.
    train_y = (np.nanmean(target[train], axis=1) - baseline[train]) / scale
    dev_y = (np.nanmean(validation[dev], axis=1) - baseline[dev]) / scale
    model = model_for(width)
    history = model.fit(
        design[train] / scale, train_y,
        sample_weight=target_count / target_count.mean(),
        validation_data=(design[dev] / scale, dev_y, dev_count / dev_count.mean()),
        epochs=40, batch_size=128, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)],
    )
    return model, scale, int(np.argmin(history.history["val_loss"]) + 1)


def run(cache, widths):
    design, target, validation, test, tariff, _, dates = prepare_weeks(cache)
    train, dev, query = split(tariff)
    baseline = design[..., 0]
    records = {}
    for width in widths:
        records[str(width)] = []
        for seed in SEEDS:
            model, scale, epoch = fit_profile_model(width, seed, design, target, validation, train, dev)
            pred = np.maximum(0, baseline[query] + scale * model.predict(
                design[query] / scale, batch_size=128, verbose=0
            ))
            val_pred = np.maximum(0, baseline[dev] + scale * model.predict(
                design[dev] / scale, batch_size=128, verbose=0
            ))
            record = {"seed": seed, "selected_epoch": epoch,
                      "november": metrics(validation[dev], val_pred),
                      "december": metrics(test[query], pred)}
            records[str(width)].append(record)
            print(width, record, flush=True)
    return {
        "input_weeks_starting": [str(date) for date in dates[dates < np.datetime64("2012-09-01")]],
        "training_target_weeks_starting": [str(date) for date in dates if
                                          "2012-09-01" <= str(date) < "2012-11-01"],
        "validation_target_weeks_starting": [str(date) for date in dates if
                                            "2012-11-01" <= str(date) < "2012-12-01"],
        "test_weeks_starting": [str(date) for date in dates[dates >= np.datetime64("2012-12-01")]],
        "train_households": len(train),
        "validation_households": len(dev),
        "test_households": len(query),
        "test_complete_household_weeks": int(np.isfinite(test[query]).all(axis=2).sum()),
        "eligible_households": {label: int((tariff == label).sum()) for label in np.unique(tariff)},
        "weekly_average_baseline": {"november": metrics(validation[dev], baseline[dev]),
                                    "december": metrics(test[query], baseline[query])},
        "widths": records,
    }


def split(tariff):
    train, heldout = train_test_split(np.arange(len(tariff)), test_size=0.30,
                                     stratify=tariff, random_state=42)
    dev, query = train_test_split(heldout, test_size=0.50,
                                  stratify=tariff[heldout], random_state=42)
    return train, dev, query


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", choices=WIDTHS, default=WIDTHS)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    result = run(args.cache, args.widths)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
