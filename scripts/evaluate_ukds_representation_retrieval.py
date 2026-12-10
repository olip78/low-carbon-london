"""Compare household representations on a common July–August to December retrieval task."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
import tensorflow as tf

from build_ukds_daily_features import HOLIDAYS, summarize_household
from evaluate_ukds_ate_report import household_features
from evaluate_ukds_contrastive_weeks import WIDTHS, encode, fit_encoder, normalize_weeks, retrieval, unit
from evaluate_ukds_event_ate import END, HALF_HOUR, SEED, START
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_hourly_profiles import LOW_KWH, comparison_sets, summarize_hours
from evaluate_ukds_profile_retrieval import retrieval_metrics
from evaluate_ukds_sb_uplift import OUTER_FOLDS
from evaluate_ukds_weekly_embedding import fit_profile_model, load_weeks, prepare_weeks


def summarize(weeks, starts):
    days = pd.DatetimeIndex((starts[:, None] + np.arange(7).astype("timedelta64[D]")).ravel())
    weekend = (days.dayofweek >= 5) | days.isin(pd.to_datetime(HOLIDAYS))
    profiles = weeks.reshape(len(weeks), len(days), 48)
    daily = pd.DataFrame(summarize_household(i, row, weekend, LOW_KWH) for i, row in enumerate(profiles))
    hourly = pd.DataFrame(summarize_hours(row, weekend, LOW_KWH) for row in profiles)
    columns = comparison_sets(daily, hourly.columns.tolist())["hourly_volume_and_shape"]
    return daily.join(hourly)[columns]


def manual_retrieval(gallery, query):
    transform = SimpleImputer(strategy="median", keep_empty_features=True)
    stats = retrieval_metrics(pd.DataFrame(transform.fit_transform(gallery)),
                              pd.DataFrame(transform.transform(query)))
    return {"top1": stats["top_1"], "top5": stats["top_5"], "median_rank": stats["median_rank"]}


def mean_shape(weeks):
    return unit(np.nanmean(unit(weeks), axis=1))


def evaluate(project, cache):
    profiles, past_y, past_dev_y, december, tariff, ids, dates = prepare_weeks(cache)
    trial_dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, _ = match(read_calendar(project), trial_dates)
    frame, *_ = household_features(project, outcomes(measure(project, trial_dates, events), events))
    index = frame.index.intersection(pd.Index(ids))
    order = pd.Index(ids).get_indexer(index)
    profiles, past_y, past_dev_y, december, tariff = (
        values[order] for values in (profiles, past_y, past_dev_y, december, tariff)
    )
    old = json.loads((project / "output/eda/contrastive-weekly-uplift.json").read_text())
    assert len(index) == sum(old["households"].values())
    dynamic = tariff == "dynamic"
    assert int(dynamic.sum()) == old["households"]["dynamic"]
    weeks, _, starts, raw_ids = load_weeks(cache)
    order = pd.Index(raw_ids).get_indexer(index)
    assert (order >= 0).all()
    np.testing.assert_array_equal(starts, dates)
    history_mask = starts < np.datetime64("2012-09-01")
    december_mask = starts >= np.datetime64("2012-12-01")
    history = weeks[order][:, history_mask]
    training = normalize_weeks(weeks[order][:, starts < np.datetime64("2012-11-01")])
    del weeks
    manual_history = summarize(history, starts[history_mask])
    manual_december = summarize(december, starts[december_mask])
    h_shape, d_shape = normalize_weeks(history), normalize_weeks(december)
    query = np.stack((np.nanmean(december, axis=1), np.nanstd(december, axis=1)), axis=-1)

    folds = []
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(outer.split(profiles, dynamic), start=1):
        ids_in_fold = np.arange(len(test))
        records = {
            "households": len(test),
            "raw_shape": retrieval(mean_shape(h_shape[test]), mean_shape(d_shape[test]), ids_in_fold),
            "manual_hourly": manual_retrieval(manual_history.iloc[test], manual_december.iloc[test]),
        }
        fit, dev = train_test_split(train, test_size=.20, random_state=SEED, stratify=dynamic[train])
        model, scale, epoch = fit_profile_model(8, SEED, profiles, past_y, past_dev_y, fit, dev)
        assert epoch == old["encoder"]["epochs_by_household_fold"][fold - 1]
        forecast_encoder = tf.keras.Model(model.input, model.get_layer("household_embedding").output)
        source = unit(forecast_encoder(profiles[test] / scale, training=False).numpy())
        destination = unit(forecast_encoder(query[test] / scale, training=False).numpy())
        records["forecast_cnn8"] = retrieval(source, destination, ids_in_fold)

        for width in WIDTHS:
            encoder = fit_encoder(width, training, train, SEED + fold)
            source, _, _ = encode(encoder, h_shape[test])
            destination, _, _ = encode(encoder, d_shape[test])
            records[f"contrastive_{width}"] = retrieval(source, destination, ids_in_fold)
        folds.append(records)
        print(f"Completed retrieval fold {fold}/{OUTER_FOLDS}: "
              + str({name: round(row["top1"], 3) for name, row in records.items()
                     if name != "households"}), flush=True)

    names = [name for name in folds[0] if name != "households"]
    return {"households": len(index), "manual_features": manual_history.shape[1],
            "train_months": "July–October 2012 (CNN encoders)",
            "gallery": "Household profiles from July–August 2012",
            "queries": "One profile per household from available complete weeks in December 2012",
            "search": "Within each held-out household fold",
            "distance": {"manual_hourly": "Standardized Euclidean", "other": "Cosine"},
            "results": {name: {metric: float(sum(fold[name][metric] * fold["households"]
                                                  for fold in folds) / len(index))
                               for metric in ("top1", "top5")} for name in names},
            "folds": folds}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    scores = evaluate(args.project, args.cache)
    args.output.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
