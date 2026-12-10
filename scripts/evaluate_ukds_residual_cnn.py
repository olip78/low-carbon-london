"""Forecast December windows by adding a learned correction to the household mean."""
import argparse
import json
from pathlib import Path
from numpy.lib.stride_tricks import sliding_window_view

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import tensorflow as tf

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_cnn_representation import WINDOWS, fit_encoder, forecast_metrics, prepare_2012, read_history
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, SEED, START, interval
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_sb_uplift import OUTER_FOLDS
from read_peak_profiles import evaluate as read_profiles


def compare_errors(prediction, actual, *, candidate="cnn_residual", benchmark="cnn_direct"):
    valid = np.isfinite(actual).all(axis=2)
    counts = valid.sum(axis=1) * actual.shape[2]
    totals = {}
    for model, estimate in prediction.items():
        error = np.where(valid[:, :, None], estimate - actual, 0)
        totals[model] = np.column_stack((np.abs(error).sum(axis=(1, 2)), np.square(error).sum(axis=(1, 2))))
    counts_sum = counts.sum()
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(len(counts), np.full(len(counts), 1 / len(counts)), size=BOOTSTRAPS)
    draw_counts = weights @ counts

    def metrics(errors, n):
        mean = errors / np.asarray(n)[..., None]
        mean[..., 1] = np.sqrt(mean[..., 1])
        return mean

    reference = totals[benchmark]
    residual = totals[candidate]
    delta = metrics(residual.sum(axis=0), counts_sum) - metrics(reference.sum(axis=0), counts_sum)
    draws = metrics(weights @ residual, draw_counts) - metrics(weights @ reference, draw_counts)
    return {key: interval(val, sample) for key, val, sample in zip(("mae_kwh", "rmse_kwh"), delta, draws.T, strict=True)}


def windows(values, width):
    return sliding_window_view(values, width, axis=-1).sum(axis=-1)


def run(project, cache, multiscale=False):
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    ids, days, history = read_history(cache)
    profiles, november, counts, december, weekend, usable = prepare_2012(history, days)
    del history
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, _ = match(read_calendar(project), dates)
    frame, *_ = household_features(project, outcomes(measure(project, dates, events), events))
    covered = frame.index.intersection(ids[usable])
    lookup = ids.get_indexer(covered)
    profiles, november, counts, december = (values[lookup] for values in (profiles, november, counts, december))
    d = covered.str.startswith("D")
    households = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    reference = json.loads((project / "output/eda/cnn-household-representation.json").read_text())
    if households != reference["households"]:
        raise ValueError("Household sample differs from the direct forecast")

    baseline = profiles[:, :, :, 0].reshape(len(d), 2, WINDOWS, 3).sum(axis=3)
    predictions = {"history_mean": baseline, **{key: np.full_like(baseline, np.nan)
                   for key in ("november_mean_correction", "cnn_direct", "cnn_residual")}}
    if multiscale:
        predictions["cnn_multiscale"] = np.full_like(baseline, np.nan)
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for i, (train, test) in enumerate(outer.split(profiles, d), start=1):
        err = november[train] - baseline[train]
        correction = (err * counts[train, :, None]).sum(axis=0) / counts[train].sum(axis=0)[:, None]
        predictions["november_mean_correction"][test] = np.maximum(0, baseline[test] + correction)
        _, predictions["cnn_direct"][test] = fit_encoder(profiles, november, counts, train, test, i)
        _, predictions["cnn_residual"][test] = fit_encoder(
            profiles, november, counts, train, test, i, baseline=baseline)
        if multiscale:
            _, predictions["cnn_multiscale"][test] = fit_encoder(
                profiles, november, counts, train, test, i, baseline=baseline, window_scales=(2, 4))
        print(f"Completed household fold {i}/{OUTER_FOLDS}", flush=True)

    daily = {name: values[:, weekend.astype(int)] for name, values in predictions.items()}
    if not all(np.isfinite(values).all() for values in daily.values()):
        raise ValueError("Non-finite predictions")
    metrics = {name: forecast_metrics(values, december) for name, values in daily.items()}
    for key in ("mae_kwh", "rmse_kwh"):
        np.testing.assert_allclose(metrics["cnn_direct"][key], reference["december_forecast"]["cnn_64"][key], atol=1e-7)
    result = {"households": households, "encoder": reference["encoder"], "folds": OUTER_FOLDS,
              "bootstrap_draws": BOOTSTRAPS, "metrics": metrics,
              "paired_residual_minus_direct": compare_errors(daily, december)}
    if multiscale:
        result["multiscale"] = {"weights": "Equal across scales after dividing errors by window length",
                                "forecast_evaluation": {}}
        previous = json.loads((project / "output/eda/residual-cnn-forecast.json").read_text())
        for key in ("mae_kwh", "rmse_kwh"):
            np.testing.assert_allclose(metrics["cnn_residual"][key], previous["metrics"]["cnn_residual"][key], atol=1e-7)
        for width in (1, 2, 4):
            observed = windows(december, width)
            estimates = {name: windows(values, width) for name, values in daily.items()}
            result["multiscale"]["forecast_evaluation"][str(width * 1.5)] = {
                "metrics": {name: forecast_metrics(values, observed) for name, values in estimates.items()},
                "paired_multiscale_minus_residual": compare_errors(
                    estimates, observed, candidate="cnn_multiscale", benchmark="cnn_residual"),
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--multiscale", action="store_true")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    if not all((args.cache / file).exists() for file in ("flat.npz", "dynamic.npz")):
        read_profiles(args.project, args.cache)
    result = run(args.project, args.cache, args.multiscale)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
