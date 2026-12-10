"""Cross-fit a raw-history CNN and estimate half-hourly CM responses with AIPW."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import tensorflow as tf

from evaluate_ukds_load_did import london_start

SEED = 42
FOLDS = 5
WIDTH = 16
FLOOR = .03
DRAWS = 4000
WINDOWS = ("cm_signal_kwh", "cm_before_kwh", "cm_after_kwh")
ORDER = (1, 0, 2)
LABELS = ("Low price before", "High price", "Low price after")
COLORS = ("#287880", "#a14c6a", "#287880")
BINS = 12


def encoder():
    history = tf.keras.Input((26, 168, 2), name="meter_history_and_mask")
    conv = tf.keras.layers.Conv2D(8, (1, 9), strides=(1, 4), padding="same", activation="relu")(history)
    conv = tf.keras.layers.Conv2D(8, (1, 5), strides=(1, 3), padding="same", activation="relu")(conv)
    weekly_pattern = tf.keras.layers.AveragePooling2D((26, 1))(conv)
    z = tf.keras.layers.Dense(WIDTH, activation="tanh", name="household_embedding")(
        tf.keras.layers.Flatten()(weekly_pattern))
    return tf.keras.Model(history, z)


class TrajectoryModel(tf.keras.Model):
    """Use context-dependent loadings on a shared household vector for each tariff."""

    def __init__(self, clock, recent, event_ids):
        super().__init__()
        self.household = encoder()
        self.clock = tf.constant(clock)
        self.recent = tf.constant(recent[..., None])
        self.event_ids = tf.constant(event_ids)
        self.week = tf.keras.Sequential([
            tf.keras.layers.Conv1D(8, 9, strides=6, activation="relu", padding="same"),
            tf.keras.layers.Conv1D(8, 5, strides=4, activation="relu", padding="same"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(8, activation="tanh"),
        ])
        self.context = tf.keras.layers.Dense(24, activation="relu")
        self.loadings = tf.keras.layers.Dense(2 * WIDTH, kernel_initializer="zeros")

    def call(self, history):
        z = self.household(history)
        recent = tf.gather(self.week(self.recent), self.event_ids)
        context = self.context(tf.concat((self.clock, recent), axis=-1))
        weights = tf.reshape(self.loadings(context), (-1, 2, WIDTH))
        return tf.einsum("bw,scw->bsc", z, weights)


def factual_mse(target, predicted):
    dynamic = target[:, -1]
    factual = predicted[:, :, 0] + dynamic[:, None] * (predicted[:, :, 1] - predicted[:, :, 0])
    arm_weights = tf.where(dynamic > 0, 1., .30)
    return arm_weights * tf.reduce_mean(tf.square(target[:, :-1] - factual), axis=1)


def fit(model, inputs, target, train, dev, *, loss):
    model.compile(optimizer=tf.keras.optimizers.legacy.Adam(.002, clipnorm=1.), loss=loss)
    fit_summary = model.fit(inputs[train], target[train], validation_data=(inputs[dev], target[dev]),
                            batch_size=96, epochs=20, verbose=0,
                            callbacks=[tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)])
    return int(np.argmin(fit_summary.history["val_loss"]) + 1)


def predict(data, local):
    y, d, history = (data[key] for key in ("y", "dynamic", "history"))
    event_ids, section = data["episodes"], data["sections"]
    observed = np.isfinite(history)
    time = local.hour + local.minute / 60
    cycles = 2 * np.pi * np.column_stack((time / 24, local.dayofyear / 365.25, local.dayofweek / 7))
    clock = np.column_stack((np.sin(cycles), np.cos(cycles), np.eye(3)[section], data["steps"])).astype(np.float32)
    predicted = np.empty((*y.shape, 2), dtype=np.float64)
    naive = np.empty_like(y)
    e, base_e = np.empty(len(y)), np.empty(len(y))
    folds = []
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(cv.split(history, d), start=1):
        train, dev = train_test_split(train, test_size=.18, stratify=d[train], random_state=SEED + fold)
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + fold)
        scale = np.nanmean(history[train])
        x = np.stack((np.where(observed, history / scale, 0), observed), axis=-1).astype(np.float32)
        # Entire event and reference meter profiles are held out for test households.
        # The context branch receives only the lead week from fitting flat-tariff homes.
        context = data["context"][train[~d[train]]].mean(axis=0) / (scale / 2)
        offsets = np.stack([y[train[d[train] == group]].mean(axis=0) for group in (0, 1)], axis=-1)
        baseline = offsets[:, d.astype(int)].T
        target = np.column_stack(((y - baseline) / scale, d)).astype(np.float32)
        model = TrajectoryModel(clock, context, event_ids)
        outcome_epoch = fit(model, x, target, train, dev, loss=factual_mse)
        predicted[test] = offsets[None, :, :] + scale * model.predict(x[test], batch_size=128, verbose=0)
        naive[test] = baseline[test]

        assignment = encoder()
        propensity = tf.keras.Model(assignment.input, tf.keras.layers.Dense(1, activation="sigmoid")(assignment.output))
        propensity_epoch = fit(propensity, x, d.astype(np.float32), train, dev, loss="binary_crossentropy")
        e[test] = propensity.predict(x[test], batch_size=128, verbose=0).ravel()
        base_e[test] = d[train].mean()
        folds.append({"fold": fold, "fit_households": len(train), "validation_households": len(dev),
                      "test_households": len(test), "outcome_epoch": outcome_epoch, "propensity_epoch": propensity_epoch})
        print(f"Fold {fold}/{FOLDS}: outcome epoch {outcome_epoch}; propensity epoch {propensity_epoch}", flush=True)

    def errors(prediction, group):
        error = y[group] - prediction[group]
        events = np.unique(event_ids)
        blocks = np.stack([error[:, (event_ids == j) & (section == w)].sum(axis=1)
                           for j in events for w in ORDER], axis=1)
        return {"half_hour_rmse_kwh": float(np.sqrt(np.mean(error**2))),
                "window_rmse_kwh": float(np.sqrt(np.mean(blocks**2))),
                "window_mean_error_kwh": dict(zip(WINDOWS, blocks.reshape(-1, len(events), 3)
                                                 .mean(axis=(0, 1))[[1, 0, 2]].tolist(), strict=True))}

    factual = np.where(d[:, None], predicted[:, :, 1], predicted[:, :, 0])
    scores = {name: {"cnn": errors(factual, group), "tariff_by_slot_mean": errors(naive, group)}
              for name, group in (("flat", ~d), ("dynamic", d))}
    propensity = {"auc": float(roc_auc_score(d, e)),
                  "cnn_brier": float(np.mean((d - e)**2)), "constant_brier": float(np.mean((d - base_e)**2))}
    for name, values, probability in (("flat", e[~d], 1 - e[~d]), ("dynamic", e[d], e[d])):
        weights = 1 / np.clip(probability, FLOOR, 1 - FLOOR)
        propensity[name] = {"quantiles_01_50_99": np.quantile(values, [.01, .5, .99]).tolist(),
                            "ess": float(weights.sum()**2 / np.sum(weights**2))}
    propensity["clipped"] = int(np.sum((e < FLOOR) | (e > 1 - FLOOR)))
    return predicted, e, scores, propensity, folds


def aipw(y, d, predictions, e):
    probability = np.clip(e, FLOOR, 1 - FLOOR)[:, None]
    m0, m1 = predictions[:, :, 0], predictions[:, :, 1]
    flat = m0 + (~d[:, None]) * (y - m0) / (1 - probability)
    dynamic = m1 + d[:, None] * (y - m1) / probability
    return flat, dynamic


def summarize(terms, d):
    points = terms.mean(axis=0)
    rng = np.random.default_rng(SEED)
    boot = np.zeros((DRAWS, terms.shape[1]))
    for group in (d, ~d):
        values = terms[group]
        n = len(values)
        draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
        boot += draws @ values / len(d)
    bounds = np.quantile(boot, [.025, .975], axis=0).T
    return [{"estimate": float(p), "ci95": bounds[i].tolist()} for i, p in enumerate(points)]


def phase_weights(data, count):
    """Rebin by elapsed window fraction while conserving kWh in every event."""
    phases = np.zeros((len(data["episodes"]), len(WINDOWS) * BINS))
    for j in range(count):
        for index, window in enumerate(ORDER):
            slots = np.flatnonzero((data["episodes"] == j) & (data["sections"] == window))
            edges = np.linspace(0, 1, len(slots) + 1)
            start, end = np.linspace(0, 1, BINS + 1)[:-1], np.linspace(0, 1, BINS + 1)[1:]
            overlap = np.minimum(edges[1:, None], end) - np.maximum(edges[:-1, None], start)
            phases[slots, index * BINS:(index + 1) * BINS] = overlap.clip(0) * len(slots) / count
    np.testing.assert_allclose(phases.sum(axis=1), 1 / count, atol=1e-14)
    return phases


def evaluate(data, reference):
    local = london_start(pd.DatetimeIndex(data["stamps"]))
    predictions, e, scores, diagnostics, folds = predict(data, local)
    y, d, events, windows = (data[key] for key in ("y", "dynamic", "episodes", "sections"))
    flat, dynamic = aipw(y, d, predictions, e)
    effect = dynamic - flat
    count = len(reference["events"])
    weights = np.column_stack([windows == w for w in range(3)] + [np.ones(len(windows), dtype=bool)]) / count
    sums = effect @ weights
    np.testing.assert_allclose(sums[:, -1], sums[:, :-1].sum(axis=1), atol=1e-11)
    phase = phase_weights(data, count)
    by_phase = effect @ phase
    np.testing.assert_allclose(by_phase.reshape(len(d), 3, BINS).sum(axis=2), sums[:, list(ORDER)], atol=1e-10)
    example = next(i for i, event in enumerate(reference["events"]) if event["day"] == "2013-10-13")
    example_rows = np.flatnonzero(events == example)
    example_rows = example_rows[np.argsort(local[example_rows])]
    summaries = summarize(np.column_stack((sums, by_phase, effect[:, example_rows])), d)
    keys = (*WINDOWS, "cm_net_kwh")
    event_only = bool(data.get("event_only", False))
    raw = y[d].mean(axis=0) - y[~d].mean(axis=0)
    windows_summary = {key: {"cnn_aipw": row, "unadjusted": float(unadjusted)}
                       for key, row, unadjusted in zip(keys, summaries[:4], raw @ weights, strict=True)}
    if not event_only:
        for key in keys:
            windows_summary[key]["report_aipw"] = reference["results"][key]["aipw"]
    return {
        "event_only": event_only,
        "definition": ("ATE on observed half-hour use during scheduled event windows." if event_only
                       else "ATE on event half-hour use minus mean use in matched no-signal windows."),
        "target_population": reference["households"], "events": reference["events"],
        "encoder": "16-dimensional Conv1D history encoder over 26 weeks of hourly 2012 meter readings with missingness mask.",
        "history_weeks": 26, "households_without_observed_history": int(np.sum(~np.isfinite(data["history"]).any(axis=(1, 2)))),
        "recent_context": "Pooled use from fitting flat-tariff households in a seven-day interval ending at least one full day before each event.",
        "interval_method": "Pointwise, tariff-stratified household bootstrap conditional on the observed calendar and fitted models.",
        "bootstrap_draws": DRAWS, "folds": folds, "propensity_floor": FLOOR, "propensity_diagnostics": diagnostics,
        "held_out_prediction": scores, "windows": windows_summary,
        "average_window_phase": dict(zip([keys[i] for i in ORDER],
                                         [summaries[4 + i * BINS:4 + (i + 1) * BINS] for i in range(3)], strict=True)),
        "slots": [{"event": reference["events"][j]["day"], "london_interval_start": stamp.isoformat(),
                   "window": keys[w], "effect": float(tau), "flat_delta": float(m0), "dynamic_delta": float(m1)}
                  for j, stamp, w, tau, m0, m1 in zip(events, local, windows, effect.mean(axis=0),
                                                       flat.mean(axis=0), dynamic.mean(axis=0), strict=True)],
        "example": {"day": reference["events"][example]["day"], "rows": example_rows.tolist(),
                    "effect_intervals": summaries[4 + 3 * BINS:]},
    }


def plot(result, output):
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.labelcolor": "#253249",
             "font.size": 10, "xtick.color": "#516171", "ytick.color": "#516171"}
    with plt.rc_context(style):
        fig = plt.figure(figsize=(10.5, 6.7), layout="constrained")
        grid = fig.add_gridspec(2, 3, height_ratios=(1, 1.25))
        axes = [fig.add_subplot(grid[0, 0])]
        axes += [fig.add_subplot(grid[0, pos], sharey=axes[0]) for pos in (1, 2)]
        for col, (ax, label, name, color) in enumerate(zip(
                axes, LABELS, result["average_window_phase"], COLORS, strict=True)):
            rows = result["average_window_phase"][name]
            x = np.linspace(0, 100, len(rows), endpoint=False) + 50 / len(rows)
            effect = np.array([row["estimate"] for row in rows])
            low, high = np.array([row["ci95"] for row in rows]).T
            ax.axhline(0, color="#8490a2", lw=.9, ls="--")
            ax.fill_between(x, low, high, color=color, alpha=.16, linewidth=0)
            ax.plot(x, effect, color=color, lw=1.6, marker=".", ms=4)
            ax.set_title(label, loc="left")
            ax.set_xticks([0, 50, 100], ["0%", "50%", "100%"])
            ax.set_xlabel("Window elapsed")
            ax.grid(axis="y", alpha=.17)
            if col:
                ax.tick_params(labelleft=False)
        axes[0].set_ylabel("ATE (kWh per bin)")
        sequence = [result["slots"][index] for index in result["example"]["rows"]]
        ax = fig.add_subplot(grid[1, :])
        x = np.arange(len(sequence)) / 2
        left = 0
        for key, color in zip([WINDOWS[i] for i in ORDER], COLORS, strict=True):
            hours = sum(row["window"] == key for row in sequence) / 2
            ax.axvspan(left, left + hours, color=color, alpha=.09, linewidth=0)
            left += hours
        ax.axhline(0, color="#8490a2", lw=.9, ls="--")
        ax.plot(x, [row["dynamic_delta"] for row in sequence], color="#a14c6a", label="Dynamic tariff")
        ax.plot(x, [row["flat_delta"] for row in sequence], color="#263854", label="Flat tariff")
        ax.set_title("Example · 13 October 2013", loc="left")
        ax.set_xlabel("London local time")
        ax.set_ylabel("kWh per household per half-hour" if result.get("event_only")
                      else "kWh per half-hour\nrelative to matched days")
        ticks = np.arange(0, len(sequence), 8)
        ax.set_xticks(x[ticks], [sequence[i]["london_interval_start"][11:16] for i in ticks])
        ax.set_xlim(0, len(sequence) / 2)
        ax.legend(frameon=False, loc="upper right", ncols=2)
        fig.suptitle("How electricity use changed during Constraint Management events\n"
                     "CNN-adjusted AIPW · 3,888 households · 13 events · pointwise 95% household intervals",
                     fontsize=13, fontweight="bold")
        fig.savefig(output, dpi=185, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event-only", action="store_true")
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    if not args.data.exists():
        from evaluate_ukds_cm_cnn_data import prepare

        prepare(args.project, args.data, event_only=args.event_only)
    with np.load(args.data) as inputs:
        data = {key: inputs[key] for key in inputs.files}
    assert args.event_only == bool(data.get("event_only", False))
    reference = json.loads((args.project / "output/eda/cm-load-shift.json").read_text())
    result = evaluate(data, reference)
    args.output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(result, args.output.with_suffix(".png"))
