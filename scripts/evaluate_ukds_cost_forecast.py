"""Compare out-of-fold predictions of control households' change in energy cost."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from catboost import CatBoostRegressor
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_ukds_daily_features import END, HALF_HOUR, START, interpolate_short_gaps, load_window
from evaluate_ukds_profile_retrieval import select_variants


FLAT_RATE = 0.14228
POST_MONTHS = tuple(f"2013-{month:02d}" for month in range(7, 13))
CATEGORICAL_SURVEY = (
    "dwelling_type",
    "central_heat_single_option",
    "water_heating_single_option",
    "work_from_home_frequency",
)
NUMERIC_SURVEY = ("listed_known_ages", "listed_under18", "listed_age65plus")
MODEL_OPTIONS = {
    "iterations": 180, "depth": 3, "learning_rate": 0.04, "l2_leaf_reg": 8,
    "loss_function": "RMSE", "verbose": False, "allow_writing_files": False, "thread_count": 2,
}
SPLIT_SEEDS = (13, 43, 73)
FOLDS = 5
N_PERMUTATIONS = 8
RIDGE_ALPHA = 10.0


def load_control_costs(project):
    gmt_end = pd.date_range(START, END, freq=HALF_HOUR, inclusive="right")
    days = len(gmt_end) / 48
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        member, = [name for name in archive.namelist() if name.endswith("/consumption_n.csv")]
        ids, readings = load_window(archive, member, gmt_end)
    interpolate_short_gaps(readings)
    pre_cost = pd.Series(readings.sum(axis=0) * FLAT_RATE / days, index=ids, name="cost_2012_gbp_day")
    pre_cost.index.name = "Household_id"

    months = pd.read_parquet(project / "data/processed/ukds-7857/household_month.parquet")
    months = months.loc[months["group"].eq("N") & months["month"].isin(POST_MONTHS)]
    costs = months.reset_index().pivot(index="Household_id", columns="month", values="cost_gbp_complete")
    post_cost = (costs.loc[:, list(POST_MONTHS)].sum(axis=1, min_count=6) / days).rename("cost_2013_gbp_day")
    return pd.concat([pre_cost, post_cost], axis=1).sort_index()


def load_sample(project):
    data = project / "data/processed/ukds-7857"
    costs = load_control_costs(project)
    history = pd.read_csv(data / "baseline_daily_features.csv", index_col="Household_id")
    survey_columns = ["Household_id", *CATEGORICAL_SURVEY, *NUMERIC_SURVEY]
    surveys = pd.read_csv(data / "households.csv", usecols=survey_columns, index_col="Household_id")
    surveys = surveys.loc[:, [*CATEGORICAL_SURVEY, *NUMERIC_SURVEY]]
    frame = costs.join(history, validate="one_to_one").join(surveys, validate="one_to_one")
    sample = frame.dropna(subset=list(costs.columns)).copy()
    survey_availability = sample.loc[:, list(surveys.columns)].notna()
    for col in CATEGORICAL_SURVEY:
        sample[col] = sample[col].fillna("__missing__").astype(object)
    target = sample["cost_2013_gbp_day"] - sample["cost_2012_gbp_day"]
    return sample, target.to_numpy(), survey_availability.any(axis=1).to_numpy(), {
        "control_households": len(costs),
        "complete_2012": int(costs["cost_2012_gbp_day"].notna().sum()),
        "complete_2013": int(costs["cost_2013_gbp_day"].notna().sum()),
        "sample_households": len(sample),
        "any_survey_feature": int(survey_availability.any(axis=1).sum()),
        "survey_feature_nonmissing": {k: int(v) for k, v in survey_availability.sum().items()},
        "target_mean_gbp_day": float(target.mean()),
        "target_sd_gbp_day": float(target.std()),
    }


def specifications(frame):
    features = select_variants(frame)
    volume = features["volume"]
    shape = features["shape"]
    survey = [*CATEGORICAL_SURVEY, *NUMERIC_SURVEY]
    combined = volume + shape + survey
    variants = {
        "volume": volume,
        "volume_shape": volume + shape,
        "volume_survey": volume + survey,
        "volume_shape_survey": combined,
        "volume_shape_survey_without_night": [column for column in combined if "_night_" not in column],
    }
    groups = {
        "volume": volume,
        "shape_all": shape,
        "period_mean_shares": features["shape_means"],
        "period_share_variation": [c for c in features["shape_variation"] if c.endswith("_sd_share")],
        "evening_peak_timing": [c for c in shape if c.endswith("_sd_minutes")],
        "survey": survey,
    }
    return variants, groups


def absolute_error(actual, predicted):
    return float(np.mean(np.abs(actual - predicted)))


def permutation_deltas(model, features, actual, groups, permutations, baseline):
    changes = {}
    for name, columns in groups.items():
        moved = features.copy()
        changes[name] = []
        for permutation in permutations:
            for column in columns:
                moved[column] = features[column].to_numpy()[permutation]
            prediction = model.predict(moved, thread_count=2)
            changes[name].append(absolute_error(actual, prediction) - baseline)
    return changes


def metrics(actual, predicted):
    errors = actual - predicted
    return {
        "mae_gbp_day": absolute_error(actual, predicted),
        "rmse_gbp_day": float(np.sqrt(np.mean(errors ** 2))),
        "r2": float(1 - np.sum(errors ** 2) / np.sum((actual - actual.mean()) ** 2)),
    }


def summarize_scores(target, predictions):
    scores = {name: [metrics(target, row) for row in rows] for name, rows in predictions.items()}
    avg = {
        name: {key: float(np.mean([score[key] for score in rows])) for key in rows[0]}
        for name, rows in scores.items()
    }
    return avg, scores


def evaluate(frame, target, survey_available):
    variants, groups = specifications(frame)
    model_names = ["mean_baseline", "ridge_volume_shape", *variants]
    predictions = {name: np.empty((len(SPLIT_SEEDS), len(target))) for name in model_names}
    with_importance = ("volume_shape", "volume_shape_survey")
    importance = {model: {name: [] for name in groups} for model in with_importance}

    for repeat, seed in enumerate(SPLIT_SEEDS):
        splitter = KFold(n_splits=FOLDS, shuffle=True, random_state=seed)
        rng = np.random.default_rng(seed)
        for train, test in splitter.split(frame):
            train_frame, test_frame = frame.iloc[train], frame.iloc[test]
            y_train, y_test = target[train], target[test]
            predictions["mean_baseline"][repeat, test] = y_train.mean()
            ridge_features = variants["volume_shape"]
            ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=RIDGE_ALPHA))
            ridge.fit(train_frame[ridge_features], y_train)
            predictions["ridge_volume_shape"][repeat, test] = ridge.predict(test_frame[ridge_features])
            permutations = [rng.permutation(len(test)) for _ in range(N_PERMUTATIONS)]
            for name, columns in variants.items():
                model = CatBoostRegressor(
                    **MODEL_OPTIONS, random_seed=seed,
                    cat_features=[col for col in columns if col in CATEGORICAL_SURVEY],
                )
                model.fit(train_frame[columns], y_train)
                heldout = test_frame[columns]
                predicted = model.predict(heldout, thread_count=2)
                predictions[name][repeat, test] = predicted
                if name in with_importance:
                    present = {key: block for key, block in groups.items() if set(block) <= set(columns)}
                    deltas = permutation_deltas(
                        model, heldout, y_test, present, permutations, absolute_error(y_test, predicted)
                    )
                    for key, changes in deltas.items():
                        importance[name][key].append((len(test), float(np.mean(changes))))

    avg_scores, scores_by_repeat = summarize_scores(target, predictions)
    survey_metrics = {
        label: summarize_scores(target[mask], {name: rows[:, mask] for name, rows in predictions.items()})[0]
        for label, mask in (("any_survey_feature", survey_available), ("no_survey_features", ~survey_available))
    }
    importance_summary = {
        model: {
            name: {
                "mean_delta_mae_gbp_day": float(np.average([delta for _, delta in rows],
                                                            weights=[n for n, _ in rows])),
                "positive_folds": sum(delta > 0 for _, delta in rows),
                "folds": len(rows),
            }
            for name, rows in group_results.items() if rows
        }
        for model, group_results in importance.items()
    }
    return {
        "features": {"ridge_volume_shape": variants["volume_shape"], **variants},
        "metrics": avg_scores,
        "metrics_by_repeat": scores_by_repeat,
        "metrics_by_survey_availability": survey_metrics,
        "grouped_permutation_importance": importance_summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    sample, target, survey_available, sample_info = load_sample(args.project)
    print(json.dumps({
        "target": "July–December 2013 minus July–December 2012, GBP per GMT calendar day",
        "sample": sample_info,
        "setup": {
            "flat_rate_gbp_kwh": FLAT_RATE,
            "folds": FOLDS,
            "split_seeds": SPLIT_SEEDS,
            "permutations_per_fold": N_PERMUTATIONS,
            "catboost": MODEL_OPTIONS,
            "ridge_alpha": RIDGE_ALPHA,
        },
        **evaluate(sample, target, survey_available),
    }, indent=2))

