"""Compare hourly and five-period UKDS profiles on out-of-sample tasks."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from catboost import CatBoostClassifier, CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_ukds_daily_features import (
    END, PERIODS, START, iter_household_profiles, summarize_household,
)
import evaluate_ukds_cost_forecast as forecast
import evaluate_ukds_profile_retrieval as knn
import evaluate_ukds_treatment_prediction as treatment


LOW_KWH = 0.1


def summarize_hours(readings, weekend, low_kwh):
    daily_kwh = readings.sum(axis=1)
    usable = np.isfinite(readings).all(axis=1) & (daily_kwh.round(10) >= low_kwh)
    hourly_kwh = readings.reshape(-1, 24, 2).sum(axis=2)
    shares = hourly_kwh[usable] / daily_kwh[usable, None]
    row = {}
    for label, days in zip(knn.DAY_TYPES, (~weekend, weekend)):
        sample = shares[days[usable]]
        mean = sample.mean(axis=0) if len(sample) else np.full(24, np.nan)
        sd = sample.std(axis=0, ddof=1) if len(sample) > 1 else np.full(24, np.nan)
        for hour, (hourly_mean, hourly_sd) in enumerate(zip(mean, sd)):
            prefix = f"profile_{label}_hour_{hour:02}_"
            row[prefix + "mean_share"] = hourly_mean
            row[prefix + "sd_share"] = hourly_sd
    return row


def hourly_features(project):
    rows = [
        {"Household_id": household, **summarize_hours(readings, weekend, LOW_KWH)}
        for ids, _, weekend, profiles in iter_household_profiles(project, START, END)
        for household, readings in zip(ids, profiles)
    ]
    result = pd.DataFrame.from_records(rows).set_index("Household_id").sort_index()
    if not result.index.is_unique:
        raise ValueError("Duplicate household IDs in the hourly table")
    return result


def check_aggregation(hourly, five_period):
    """The sum of hourly means must reproduce each existing period mean."""
    if not hourly.index.equals(five_period.index):
        raise ValueError("The hourly and five-period household indices differ")
    for day_type in knn.DAY_TYPES:
        prefix = f"profile_{day_type}_"
        for period, start, end in PERIODS:
            cols = [f"{prefix}hour_{h:02}_mean_share" for h in range(start, end)]
            summed = hourly[cols].sum(axis=1, min_count=len(cols))
            np.testing.assert_allclose(summed, five_period[prefix + period + "_mean_share"],
                                       atol=1e-8, rtol=0, equal_nan=True)


def comparison_sets(original, hourly_cols):
    features = knn.select_variants(original)
    timing = [col for col in features["shape"] if col.endswith("_sd_minutes")]
    return {
        "five_period_shape": features["shape"],
        "hourly_shape": hourly_cols + timing,
        "five_period_volume_and_shape": features["volume_and_shape"],
        "hourly_volume_and_shape": features["volume"] + hourly_cols + timing,
    }


def cost_comparison(project, hourly, variants):
    sample, target, _, _ = forecast.load_sample(project)
    frame = sample.join(hourly, validate="one_to_one")
    sets = {name: cols for name, cols in variants.items() if name.endswith("_volume_and_shape")}
    predictions = {
        name: np.empty((len(forecast.SPLIT_SEEDS), len(target)))
        for name in sets
    }
    for repeat, seed in enumerate(forecast.SPLIT_SEEDS):
        splitter = KFold(n_splits=forecast.FOLDS, shuffle=True, random_state=seed)
        for train, test in splitter.split(frame):
            for name, cols in sets.items():
                model = CatBoostRegressor(**forecast.MODEL_OPTIONS, random_seed=seed)
                model.fit(frame.iloc[train][cols], target[train])
                predictions[name][repeat, test] = model.predict(frame.iloc[test][cols], thread_count=2)
    average, by_repeat = forecast.summarize_scores(target, predictions)
    hourly_key, period_key = "hourly_volume_and_shape", "five_period_volume_and_shape"
    changes = [
        {key: new[key] - old[key] for key in old}
        for old, new in zip(by_repeat[period_key], by_repeat[hourly_key])
    ]
    return {
        "households": len(frame),
        "metrics": average,
        "metrics_by_repeat": by_repeat,
        "hourly_minus_five_period_by_repeat": changes,
    }


def group_comparison(project, hourly, sets):
    _, sample = treatment.load_sample(project)
    frame = sample.join(hourly, validate="one_to_one")
    labels = frame["group"].eq("D").to_numpy(dtype=int)
    seed = treatment.SEED
    train, test = train_test_split(np.arange(len(frame)), test_size=0.5,
                                   stratify=labels, random_state=seed)
    y_test = labels[test]
    samples = treatment.bootstrap_samples(y_test, np.random.default_rng(seed))
    results = {}
    for model_name in ("logistic", "catboost"):
        evaluations = {}
        bootstrap = {}
        for variant, cols in sets.items():
            if model_name == "logistic":
                model = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
                )
            else:
                model = CatBoostClassifier(**treatment.CATBOOST_OPTIONS)
            model.fit(frame.iloc[train][cols], labels[train])
            scores = model.predict_proba(frame.iloc[test][cols])[:, 1]
            draws = treatment.roc_auc_draws(y_test, scores, samples)
            evaluations[variant] = treatment.summarize(y_test, scores, draws)
            bootstrap[variant] = draws
        results[model_name] = {
            "metrics": evaluations,
            "hourly_minus_five_period_auc": {
                key: {
                    "difference": evaluations["hourly_" + key]["roc_auc"]
                    - evaluations["five_period_" + key]["roc_auc"],
                    "paired_bootstrap_95ci": treatment.interval(
                        bootstrap["hourly_" + key] - bootstrap["five_period_" + key]
                    ),
                }
                for key in ("shape", "volume_and_shape")
            },
        }
    return {
        "train_households": len(train),
        "test_households": len(test),
        "test_dynamic_group": int(y_test.sum()),
        "models": results,
    }


def summarize_for_knn(household, readings, weekend, low_kwh):
    row = summarize_household(household, readings, weekend, low_kwh)
    row.update(summarize_hours(readings, weekend, low_kwh))
    return row


def knn_comparison(project):
    frames = knn.build_experiment_frames(project, summarize=summarize_for_knn)
    reference = frames["h1"]
    hourly_cols = [name for name in reference.columns if "_hour_" in name]
    sets = comparison_sets(reference.drop(columns=hourly_cols), hourly_cols)
    return knn.evaluate(frames, variants=sets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--hourly-output", type=Path, help="Override the hourly feature table destination")
    mode.add_argument("--knn", action="store_true", help="Run the household retrieval experiment")
    args = parser.parse_args()
    if args.knn:
        print(json.dumps(knn_comparison(args.project), indent=2))
        return
    data_dir = args.project / "data/processed/ukds-7857"
    existing = pd.read_csv(data_dir / "baseline_daily_features.csv", index_col="Household_id").sort_index()
    hourly = hourly_features(args.project)
    check_aggregation(hourly, existing)
    variants = comparison_sets(existing, hourly.columns.tolist())
    result = {
        "features_window": "July–December 2012, Europe/London",
        "hourly_feature_count": len(hourly.columns),
        "feature_counts": {name: len(cols) for name, cols in variants.items()},
        "cost_forecast": cost_comparison(args.project, hourly, variants),
        "tariff_group": group_comparison(args.project, hourly, variants),
    }
    output = args.hourly_output or data_dir / "baseline_hourly_features.parquet"
    with TemporaryDirectory(dir=output.parent) as tmp:
        draft = Path(tmp) / output.name
        hourly.to_parquet(draft)
        draft.replace(output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

