"""Check whether baseline demand profiles predict the recorded UKDS tariff group."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate_ukds_profile_retrieval import MIN_PEAK_DAYS, MIN_SHAPE_DAYS, eligible, select_variants


SEED = 42
N_BOOTSTRAP = 1000
VARIANTS = ("volume", "shape", "volume_and_shape", "all_behavior")
CATBOOST_OPTIONS = {
    "iterations": 250,
    "depth": 3,
    "learning_rate": 0.04,
    "l2_leaf_reg": 8,
    "loss_function": "Logloss",
    "random_seed": SEED,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": 2,
}


def load_sample(project):
    data = project / "data/processed/ukds-7857"
    profiles = pd.read_csv(data / "baseline_daily_features.csv", index_col="Household_id").sort_index()
    group = pd.read_csv(data / "households.csv", usecols=["Household_id", "group"], index_col="Household_id")
    frame = profiles.loc[eligible(profiles)].join(group, validate="one_to_one")
    if not frame["group"].isin(["D", "N"]).all():
        raise ValueError("Missing or unrecognized tariff group")
    return profiles.join(group, validate="one_to_one"), frame


def bootstrap_samples(labels, rng):
    """Resample the held-out households within each tariff group."""
    strata = [np.flatnonzero(labels == label) for label in (0, 1)]
    return np.concatenate(
        [rng.choice(indices, (N_BOOTSTRAP, len(indices)), replace=True) for indices in strata], axis=1
    )


def roc_auc_draws(labels, scores, samples):
    return np.array([roc_auc_score(labels[row], scores[row]) for row in samples])


def interval(draws):
    return np.quantile(draws, (0.025, 0.975)).tolist()


def summarize(labels, scores, draws):
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "roc_auc_bootstrap_95ci": interval(draws),
        "average_precision": float(average_precision_score(labels, scores)),
        "brier": float(brier_score_loss(labels, scores)),
    }


def score_deciles(labels, scores):
    order = np.argsort(scores, kind="stable")
    return [
        {
            "decile": decile,
            "households": int(len(indices)),
            "mean_predicted_d_share": float(scores[indices].mean()),
            "observed_d_share": float(labels[indices].mean()),
        }
        for decile, indices in enumerate(np.array_split(order, 10), start=1)
    ]


def evaluate(frame):
    labels = frame["group"].eq("D").to_numpy(dtype=int)
    train, test = train_test_split(
        np.arange(len(frame)), test_size=0.5, stratify=labels, random_state=SEED
    )
    y_train, y_test = labels[train], labels[test]
    samples = bootstrap_samples(y_test, np.random.default_rng(SEED))
    base_scores = np.full(len(test), y_train.mean())
    baseline = summarize(y_test, base_scores, np.full(N_BOOTSTRAP, 0.5))
    scores_by_model = {}

    features = select_variants(frame)
    for name in ("logistic", "catboost"):
        evaluations = {}
        bootstrap_by_variant = {}
        for variant in VARIANTS:
            cols = features[variant]
            if name == "logistic":
                model = make_pipeline(
                    SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
                )
            else:
                model = CatBoostClassifier(**CATBOOST_OPTIONS)
            model.fit(frame.iloc[train][cols], y_train)
            scores = model.predict_proba(frame.iloc[test][cols])[:, 1]
            draws = roc_auc_draws(y_test, scores, samples)
            bootstrap_by_variant[variant] = draws
            evaluations[variant] = {"features": cols, **summarize(y_test, scores, draws)}
            if variant == "volume_and_shape":
                evaluations[variant]["score_deciles"] = score_deciles(y_test, scores)
        combined, volume = "volume_and_shape", "volume"
        scores_by_model[name] = {
            "variants": evaluations,
            "adding_shape_to_volume_delta_auc": (
                evaluations[combined]["roc_auc"] - evaluations[volume]["roc_auc"]
            ),
            "adding_shape_to_volume_paired_bootstrap_95ci": interval(
                bootstrap_by_variant[combined] - bootstrap_by_variant[volume]
            ),
        }
    return {
        "train_households": int(len(train)),
        "test_households": int(len(test)),
        "train_dynamic_group": int(y_train.sum()),
        "test_dynamic_group": int(y_test.sum()),
        "test_dynamic_share": float(y_test.mean()),
        "constant_train_prevalence": baseline,
        "models": scores_by_model,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    all_profiles, sample = load_sample(args.project)
    print(json.dumps({
        "features_window": "July–December 2012",
        "min_shape_days": list(MIN_SHAPE_DAYS),
        "min_peak_days_per_day_type": MIN_PEAK_DAYS,
        "all_households_by_group": all_profiles["group"].value_counts().to_dict(),
        "included_households_by_group": sample["group"].value_counts().to_dict(),
        "seed": SEED,
        "bootstrap_repetitions": N_BOOTSTRAP,
        "catboost_options": CATBOOST_OPTIONS,
        **evaluate(sample),
    }, indent=2))

