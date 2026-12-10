"""Cross-period household retrieval and forward load forecasts for six profiles."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from threadpoolctl import threadpool_limits

from build_ukds_daily_features import iter_household_profiles, summarize_household
from build_ukds_weekly_flexibility import summarize as summarize_flexibility
from evaluate_ukds_contrastive_weeks import encode, fit_encoder, normalize_weeks, retrieval, unit
from evaluate_ukds_day_types import encode as encode_day_types, fit_dictionary, load_day_shapes
from evaluate_ukds_event_ate import SEED
from evaluate_ukds_harmonics import feature_frame as harmonic_features
from evaluate_ukds_hourly_profiles import LOW_KWH, summarize_hours
from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_recent_week_cnn import HOURS, examples, forecast_fold, lags
from evaluate_ukds_representation_retrieval import manual_retrieval, summarize
from evaluate_ukds_sb_uplift import OUTER_FOLDS
from evaluate_ukds_weekend_ratios import feature_frame as weekend_ratios
from evaluate_ukds_weekly_embedding import load_weeks
from evaluate_ukds_weekly_stability import feature_frame as weekly_stability

WIDTHS = (8, 16, 32)
CONTRASTIVE_WIDTHS = (8, 16)
PROFILE_START = "2012-07-02"
PROFILE_END = "2012-10-01"  # Exclusive.


def forecast_windows(dates):
    triplets = lags(dates, np.flatnonzero(dates >= np.datetime64("2012-10-15")))
    target = dates[triplets[:, -1]]
    return {
        "fit": triplets[target < np.datetime64("2012-11-26")],
        "dev": triplets[target == np.datetime64("2012-11-26")],
        "test": triplets[(target >= np.datetime64("2012-12-01")) & (target < np.datetime64("2012-12-24"))],
    }


def handcrafted_history(project, household_ids):
    """Build the consumption blocks using readings before the forecast-profile cutoff."""
    dates = {"start": PROFILE_START, "end": PROFILE_END}
    daily_rows, hourly_rows, flexibility = [], [], []
    for ids, days, weekend, readings in iter_household_profiles(project, **dates):
        selected = pd.Index(ids).isin(household_ids)
        ids = pd.Index(np.asarray(ids)[selected], name="Household_id")
        readings = readings[selected]
        daily_rows.append(pd.DataFrame(
            (summarize_household(key, row, weekend, LOW_KWH) for key, row in zip(ids, readings)),
            index=ids,
        ).drop(columns="Household_id"))
        hourly_rows.append(pd.DataFrame(
            (summarize_hours(row, weekend, LOW_KWH) for row in readings), index=ids,
        ))
        flexibility.append(summarize_flexibility(ids, days, weekend, readings))
    daily = pd.concat(daily_rows, verify_integrity=True)
    reference_date = pd.Timestamp(PROFILE_START) + (pd.Timestamp(PROFILE_END) - pd.Timestamp(PROFILE_START)) // 2
    stability = weekly_stability(project, **dates).drop(
        columns=["calendar_weeks", "complete_weeks", "low_weeks", "retained_weeks"],
    )
    blocks = [
        daily[select_variants(daily)["volume_and_shape"]],
        pd.concat(flexibility, verify_integrity=True),
        pd.concat(hourly_rows, verify_integrity=True),
        weekend_ratios(project, **dates),
        stability,
        harmonic_features(project, **dates, reference_date=reference_date),
    ]
    blocks = [block.loc[household_ids, ~block.columns.str.endswith(("_valid_weeks", "_valid_days"))]
              for block in blocks]
    history = pd.concat(blocks, axis=1, verify_integrity=True)
    ids, shapes, weekend = load_day_shapes(project, **dates)
    order = ids.get_indexer(household_ids)
    if (order < 0).any():
        raise ValueError("Missing day-type data for a forecast household")
    return history, shapes[order], weekend


def handcrafted_for_fold(history, shapes, weekend, train, feature_count):
    with threadpool_limits(limits=2):
        dictionary = fit_dictionary(shapes, train)
        day_types, _, _ = encode_day_types(dictionary, shapes, weekend, history.index)
    profile = history.join(day_types, validate="one_to_one")
    if profile.shape[1] != feature_count:
        raise ValueError("The forecast and trial profiles must use the same feature blocks")
    return profile.to_numpy()


def encode_period(encoder, hourly, scale):
    # The forecast encoder applies shared convolutions before averaging over the weeks.
    # Run that same pooling on available complete weeks in each comparison period.
    valid = np.isfinite(hourly).all(axis=2)
    homes, weeks = np.where(valid)
    x = hourly[homes, weeks] / scale
    x = np.stack((x, np.ones_like(x)), axis=-1).astype(np.float32)
    conv1 = encoder.layers[1].layer
    conv2 = encoder.layers[2].layer
    weekly = tf.keras.Sequential([conv1, conv2]).predict(x, batch_size=256, verbose=0)
    pooled = np.zeros((len(hourly), np.prod(weekly.shape[1:])), dtype=np.float32)
    np.add.at(pooled, homes, weekly.reshape(len(weekly), -1))
    counts = valid.sum(axis=1, keepdims=True)
    assert (counts > 0).all()
    return unit(encoder.get_layer("household_embedding")(pooled / counts).numpy())


def forecasting(profiles, hourly, windows, train, test):
    fit, query = (examples(hourly, windows[period], rows)
                  for period, rows in (("fit", train), ("test", test)))
    baseline = query[1].mean(axis=-1)
    target = fit[2] - fit[1].mean(axis=-1)
    points = {"two_week_mean": float(np.square(query[2] - baseline).sum())}
    for name, profile in {"recent_only": np.empty((len(hourly), 0)), **profiles}.items():
        def predictors(data):
            return np.column_stack((data[1].reshape(len(data[0]), -1), profile[data[0]]))
        model = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=100))
        model.fit(predictors(fit), target)
        prediction = np.maximum(0, baseline + model.predict(predictors(query)))
        points[name] = float(np.square(query[2] - prediction).sum())
    return query[2].size, len(query[0]), points


def evaluate(bundle, household_ids, cache, project):
    weeks, _, dates, ids = load_weeks(cache)
    rows = pd.Index(ids).get_indexer(household_ids)
    assert (rows >= 0).all()
    weeks = weeks[rows]
    hourly = weeks.reshape(len(weeks), len(dates), HOURS, 2).sum(axis=-1)
    gallery = (dates >= np.datetime64(PROFILE_START)) & (dates + np.timedelta64(6, "D") < np.datetime64(PROFILE_END))
    contrast_training = normalize_weeks(weeks[:, dates < np.datetime64("2012-11-01")])
    query = dates >= np.datetime64("2012-12-01")
    gallery_weeks, query_weeks = normalize_weeks(weeks[:, gallery]), normalize_weeks(weeks[:, query])
    manual_gallery = summarize(weeks[:, gallery], dates[gallery])
    manual_query = summarize(weeks[:, query], dates[query])
    windows = forecast_windows(dates)
    if any((dates[triplets[:, 0]] < np.datetime64(PROFILE_END)).any() for triplets in windows.values()):
        raise ValueError("Fixed household profiles must precede all forecast input weeks")
    history, day_shapes, weekend = handcrafted_history(project, household_ids)
    feature_count = bundle["manual"].shape[1]
    folds = []
    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        fit, dev = train_test_split(train, test_size=.20, random_state=SEED, stratify=bundle["dynamic"][train])
        complete = (np.isfinite(hourly[test][:, gallery]).all(axis=2).any(axis=1)
                    & np.isfinite(hourly[test][:, query]).all(axis=2).any(axis=1))
        search = test[complete]
        indices = np.arange(len(search))
        scores = {"manual": manual_retrieval(manual_gallery.iloc[search], manual_query.iloc[search])}

        def forecast_retrieval(name, encoder, scale):
            width = int(name.removeprefix("recent_cnn"))
            scores[f"cnn{width}"] = retrieval(encode_period(encoder, hourly[search][:, gallery], scale),
                                               encode_period(encoder, hourly[search][:, query], scale), indices)

        reps, _ = forecast_fold(hourly, hourly[:, gallery], manual_gallery.to_numpy(), windows, fit, dev, test, fold,
                                encoder_callback=forecast_retrieval)
        for width in WIDTHS:
            np.testing.assert_allclose(reps[f"recentcnn{width}_{fold}"], bundle[f"recentcnn{width}_{fold}"],
                                       atol=2e-6, rtol=2e-6)
        for width in CONTRASTIVE_WIDTHS:
            encoder = fit_encoder(width, contrast_training, fit, SEED + fold)
            first, _, _ = encode(encoder, gallery_weeks[search])
            second, _, _ = encode(encoder, query_weeks[search])
            scores[f"contrastive{width}"] = retrieval(first, second, indices)
        manual_forecast = handcrafted_for_fold(history, day_shapes, weekend, train, feature_count)
        profiles = {"manual": manual_forecast, **{f"cnn{w}": bundle[f"recentcnn{w}_{fold}"] for w in WIDTHS},
                    **{f"contrastive{w}": bundle[f"contrastive_{w}_{fold}"] for w in CONTRASTIVE_WIDTHS}}
        slots, forecast_examples, squared_errors = forecasting(profiles, hourly, windows, train, test)
        folds.append({"retrieval_households": len(search), "retrieval": scores, "forecast_slots": slots,
                      "forecast_household_weeks": forecast_examples, "forecast_squared_error": squared_errors})
        print(f"Retrieval and forecast fold {fold}/{OUTER_FOLDS} complete.", flush=True)
    n = sum(row["retrieval_households"] for row in folds)
    slots = sum(row["forecast_slots"] for row in folds)
    return {
        "retrieval_periods": ["July–September 2012", "December 2012"],
        "forecast_test_targets": dates[windows["test"][:, -1]].astype(str).tolist(),
        "retrieval_households": n,
        "forecast_household_weeks": sum(row["forecast_household_weeks"] for row in folds),
        "handcrafted_forecast_start": PROFILE_START,
        "handcrafted_forecast_end_exclusive": PROFILE_END,
        "handcrafted_forecast_features": feature_count,
        "handcrafted_retrieval_features": manual_gallery.shape[1],
        "retrieval": {
            name: {key: sum(row["retrieval"][name][key] * row["retrieval_households"] for row in folds) / n
                   for key in ("top1", "top5")}
            for name in folds[0]["retrieval"]
        },
        "forecast_rmse_kwh_per_hour": {
            name: float(np.sqrt(sum(row["forecast_squared_error"][name] for row in folds) / slots))
            for name in folds[0]["forecast_squared_error"]
        },
        "folds": folds,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--households", type=Path, help="IDs in fold-inputs order, defaults to households.npy in the prepared directory")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    households = args.households or args.prepared / "households.npy"
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = evaluate(bundle, np.load(households), args.cache, args.project)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
