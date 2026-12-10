"""Explore who saved most on the Low Carbon London dynamic tariff."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostRegressor
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_tariff_did import (
    CATEGORICAL_SURVEY,
    HALFYEAR_DAYS,
    N_FOLDS,
    NUMERIC_SURVEY,
    SEED,
    build_panel,
    dr_did,
    estimate,
    fit_nuisances,
    preparation,
)


CATBOOST_OPTIONS = {
    "iterations": 250,
    "depth": 3,
    "learning_rate": 0.04,
    "l2_leaf_reg": 8,
    "loss_function": "RMSE",
    "random_seed": SEED,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": 2,
}
SUBGROUPS = (
    "pre",
    "profile_weekday_evening_peak_mean_share",
    "profile_weekday_evening_peak_time_sd_minutes",
)


def fit_regression(features, outcome, categories):
    model = CatBoostRegressor(**CATBOOST_OPTIONS, cat_features=categories)
    model.fit(features, outcome)
    return model


def predict_xlearner(train_frame, query_frame, columns, post, treated, *, return_stages=False, fit_model=fit_regression):
    features = train_frame.loc[:, columns]
    query = query_frame.loc[:, columns]
    categories = [name for name in CATEGORICAL_SURVEY if name in columns]
    propensity_model = make_pipeline(preparation(columns), LogisticRegression(C=1.0, max_iter=1000))
    propensity_model.fit(features, treated)
    e = propensity_model.predict_proba(query)[:, 1]

    cat_features, cat_query = features.copy(), query.copy()
    for name in categories:
        cat_features[name] = cat_features[name].fillna("__missing__").astype(object)
        cat_query[name] = cat_query[name].fillna("__missing__").astype(object)
    control, dynamic = cat_features.loc[~treated], cat_features.loc[treated]
    m0 = fit_model(control, post[~treated], categories)
    m1 = fit_model(dynamic, post[treated], categories)
    s1 = m0.predict(dynamic) - post[treated]
    s0 = post[~treated] - m1.predict(control)
    tau1 = fit_model(dynamic, s1, categories)
    tau0 = fit_model(control, s0, categories)
    t1, t0 = tau1.predict(cat_query), tau0.predict(cat_query)
    cate = (1 - e) * t1 + e * t0
    predictions = cate, m0.predict(cat_query), m1.predict(cat_query), e
    return (*predictions, t0, t1) if return_stages else predictions


def xlearner(panel, columns, treated, folds):
    post = panel["post"].to_numpy()
    cate, factual, propensity = (np.empty(len(panel)) for _ in range(3))
    for train, test in folds:
        predictions, flat, dynamic, e = predict_xlearner(
            panel.iloc[train], panel.iloc[test], columns, post[train], treated[train]
        )
        cate[test] = predictions
        factual[test] = np.where(treated[test], dynamic, flat)
        propensity[test] = e
    return cate, factual, propensity


def summarize_cate(cate, actual_post, treated):
    predicted_effect = float(cate.mean())
    treated_effect = float(cate[treated].mean())
    result = {
        "sample_ate_gbp_day": predicted_effect,
        "att_gbp_day": treated_effect,
        "atu_gbp_day": float(cate[~treated].mean()),
        "att_gbp_halfyear": treated_effect * HALFYEAR_DAYS,
        "att_percent_of_estimated_flat_bill": 100 * treated_effect / (actual_post[treated].mean() + treated_effect),
    }
    return result


def compare_tertiles(panel, variable, cate, treated, delta, e, trend):
    values = panel[variable]
    thresholds = values.quantile([1 / 3, 2 / 3]).to_numpy()
    groups = {
        "low": values.le(thresholds[0]).to_numpy(),
        "middle": (values.gt(thresholds[0]) & values.le(thresholds[1])).to_numpy(),
        "high": values.gt(thresholds[1]).to_numpy(),
    }
    post = panel["post"].to_numpy()
    parts = {}
    for name, mask in groups.items():
        group_d = treated[mask]
        group_post = post[mask]
        group_did = dr_did(group_d, delta[mask], e[mask], trend[mask])
        att = group_did["estimate_gbp_day"]
        parts[name] = {
            "households": int(mask.sum()),
            "dynamic_households": int(group_d.sum()),
            "mean_modifier": float(values[mask].mean()),
            "xlearner": summarize_cate(cate[mask], group_post, group_d),
            "dr_did_att": group_did,
            "dr_did_att_gbp_halfyear": att * HALFYEAR_DAYS,
            "dr_did_att_percent_of_estimated_flat_bill": 100 * att / (group_post[group_d].mean() + att),
        }
    high = parts["high"]["dr_did_att"]
    low = parts["low"]["dr_did_att"]
    return {
        "thresholds": thresholds.tolist(),
        "missing_households": int(values.isna().sum()),
        "groups": parts,
        "dr_did_high_minus_low": estimate(
            high["estimate_gbp_day"] - low["estimate_gbp_day"],
            np.hypot(high["se_gbp_day"], low["se_gbp_day"]),
        ),
    }


def evaluate(panel):
    treated = panel["group"].eq("D").to_numpy()
    post = panel["post"].to_numpy()
    delta = panel["change"].to_numpy()
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(panel, treated))
    variants = select_variants(panel)
    survey = list(CATEGORICAL_SURVEY + NUMERIC_SURVEY)
    columns = ["pre", *variants["volume_and_shape"], *survey]
    cate, factual, propensity = xlearner(panel, columns, treated, folds)
    e, trend = fit_nuisances(panel, columns, treated, delta, folds)

    e_control = propensity[~treated]
    e_dynamic = propensity[treated]
    support = (propensity >= max(e_control.min(), e_dynamic.min())) & (
        propensity <= min(e_control.max(), e_dynamic.max())
    )
    return {
        "families": len(panel),
        "dynamic_families": int(treated.sum()),
        "flat_families": int((~treated).sum()),
        "folds": N_FOLDS,
        "seed": SEED,
        "catboost": CATBOOST_OPTIONS,
        "features": columns,
        "xlearner": {
            **summarize_cate(cate, post, treated),
            "factual_mae_flat_gbp_day": float(np.abs(factual[~treated] - post[~treated]).mean()),
            "factual_mae_dynamic_gbp_day": float(np.abs(factual[treated] - post[treated]).mean()),
            "common_propensity_range_n": int(support.sum()),
            "common_propensity_range_dynamic_n": int(treated[support].sum()),
            "common_propensity_range_effects": summarize_cate(cate[support], post[support], treated[support]),
        },
        "dr_did": dr_did(treated, delta, e, trend),
        "subgroups": {
            variable: compare_tertiles(panel, variable, cate, treated, delta, e, trend)
            for variable in SUBGROUPS
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    panel, _ = build_panel(args.project)
    print(json.dumps(evaluate(panel), indent=2, allow_nan=False))

