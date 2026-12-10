"""Estimate and test X-learner uplift on 2013 high-price consumption shares."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor

from evaluate_ukds_2013_uplift import annual_sample, metrics
from evaluate_ukds_tariff_did import N_FOLDS, SEED, preparation
from evaluate_ukds_xlearner import predict_xlearner

PARAMETERS = [
    {"xgbregressor__max_depth": [2], "xgbregressor__n_estimators": [180], "xgbregressor__reg_lambda": [12]},
    {"xgbregressor__max_depth": [3], "xgbregressor__n_estimators": [300], "xgbregressor__reg_lambda": [8]},
    {"xgbregressor__max_depth": [4], "xgbregressor__n_estimators": [350], "xgbregressor__reg_lambda": [5]},
]


def train_and_predict(frame, features, y, d, train, test):
    selected = []

    def fit_xgb(x, target, categories):
        pipe = make_pipeline(
            preparation(x.columns),
            XGBRegressor(learning_rate=.04, subsample=.85, colsample_bytree=.85,
                         random_state=SEED, n_jobs=2, tree_method="hist"),
        )
        search = GridSearchCV(pipe, PARAMETERS, scoring="neg_root_mean_squared_error",
                              cv=KFold(3, shuffle=True, random_state=SEED),
                              error_score="raise")
        search.fit(x, target)
        selected.append({key.split("__", 1)[1]: value for key, value in search.best_params_.items()})
        return search.best_estimator_

    # The shared X-learner reports savings (control minus treated).
    # In this analysis a negative treatment-minus-control effect means lower share.
    savings, m0, m1, e = predict_xlearner(
        frame.iloc[train], frame.iloc[test], features, y[train], d[train], fit_model=fit_xgb,
    )
    return -savings, m0, m1, e, dict(zip(("outcome_control", "outcome_dynamic",
                                         "effect_dynamic", "effect_control"), selected))


def averages(tau, d):
    return {
        "ate_pp": float(tau.mean()), "att_pp": float(tau[d].mean()), "atu_pp": float(tau[~d].mean()),
        "prediction_quantiles_pp": dict(zip(("p10", "p50", "p90"), np.quantile(tau, [.1, .5, .9]).tolist())),
    }


def ranking(score, effect, d):
    ordered = np.argsort(effect, kind="stable")
    strong, middle, weak = np.array_split(ordered, 3)
    groups = {
        label: {"households": int(len(indices)), "dynamic": int(d[indices].sum()),
                "predicted_pp": float(effect[indices].mean()), "aipw_pp": float(score[indices].mean())}
        for label, indices in (("stronger_decline", strong), ("middle", middle), ("weaker_decline", weak))
    }
    gap = score[strong].mean() - score[weak].mean()
    se = np.sqrt(score[strong].var(ddof=1) / len(strong) + score[weak].var(ddof=1) / len(weak))
    return {"groups": groups, "strong_minus_weak_pp": float(gap),
            "conditional_ci95_pp": [float(gap - 1.96 * se), float(gap + 1.96 * se)]}


def evaluate_holdout(frame, features, y, d):
    train, test = train_test_split(np.arange(len(frame)), test_size=.5, stratify=d, random_state=SEED)
    xl_test, flat_test, dynamic_test, propensity, holdout_settings = train_and_predict(
        frame, features, y, d, train, test
    )
    # AIPW evaluation of ranking on an independent half. It uses only held-out outcomes.
    treated = d[test]
    score = (dynamic_test - flat_test + treated * (y[test] - dynamic_test) / propensity
             - (~treated) * (y[test] - flat_test) / (1 - propensity))
    supported = (propensity >= .05) & (propensity <= .95)
    return {
        "households": len(test),
        "propensity_range": [float(propensity.min()), float(propensity.max())],
        "settings": holdout_settings,
        "x_learner": ranking(score, xl_test, treated),
        "tuned_t_learner": ranking(score, dynamic_test - flat_test, treated),
        "overlap_sensitivity": {
            "propensity_bounds": [.05, .95],
            "households": int(supported.sum()),
            "dynamic_households": int(treated[supported].sum()),
            "x_learner": ranking(score[supported], xl_test[supported], treated[supported]),
            "tuned_t_learner": ranking(score[supported], (dynamic_test - flat_test)[supported], treated[supported]),
        },
    }


def evaluate(project, previous):
    frame, features, metadata = annual_sample(project)
    if any(metadata[key] != previous[key] for key in metadata):
        raise ValueError("The annual inputs differ from the original T-learner run")
    d = frame["group"].eq("D").to_numpy()
    y = frame["share_pp"].to_numpy()
    xl, flat, dynamic, baseline = np.empty((4, len(frame)))
    counts = {stage: Counter() for stage in ("outcome_control", "outcome_dynamic",
                                             "effect_dynamic", "effect_control")}
    outer = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for train, test in outer.split(frame, d):
        xl[test], flat[test], dynamic[test], _, settings = train_and_predict(frame, features, y, d, train, test)
        baseline[test] = np.where(d[test], y[train[d[train]]].mean(), y[train[~d[train]]].mean())
        for stage, params in settings.items():
            counts[stage][json.dumps(params, sort_keys=True)] += 1
    return {
        **metadata,
        "parameter_grid": PARAMETERS,
        "original_t_learner": previous["xgboost_t_learner"],
        "tuned_t_learner": averages(dynamic - flat, d),
        "x_learner": averages(xl, d),
        "shared_outcome_models": {
            name: metrics(y[mask], prediction[mask], baseline[mask])
            for name, mask, prediction in (("control", ~d, flat), ("dynamic", d, dynamic))
        },
        "selected_settings": {stage: [{"settings": json.loads(key), "folds": count}
                                      for key, count in options.items()]
                              for stage, options in counts.items()},
        "holdout": evaluate_holdout(frame, features, y, d),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    prior = json.loads((args.project / "output/eda/uplift-2013.json").read_text())
    print(json.dumps(evaluate(args.project, prior), indent=2, allow_nan=False))
