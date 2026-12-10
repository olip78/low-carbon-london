"""Measure the internal models of both estimators on the common holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from xgboost import XGBRegressor
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from evaluate_ukds_tariff_did import FLAT_RATE, SEED, build_panel, dr_did, preparation
from evaluate_ukds_xlearner import predict_xlearner
from evaluate_ukds_xlearner_holdout import crossfit_did, feature_blocks, normalized_outcome


def regression(y, pred):
    error = 100 * (y - pred)
    return {
        "mae_p_kwh": float(np.abs(error).mean()),
        "rmse_p_kwh": float(np.sqrt(np.mean(error**2))),
        "r2": float(r2_score(y, pred)),
    }


def classification(y, p):
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
    }


def fit_xgb(features, outcome, categories):
    model = make_pipeline(
        preparation(features.columns),
        XGBRegressor(n_estimators=180, max_depth=3, learning_rate=0.04,
                     reg_lambda=8, random_state=SEED, n_jobs=2),
    )
    return model.fit(features, outcome)


def evaluate(project):
    panel, _ = build_panel(project)
    weekly = pd.read_parquet(project / "data/processed/ukds-7857/baseline_weekly_flexibility.parquet")
    panel = panel.join(weekly, validate="one_to_one")
    panel, base = normalized_outcome(panel)
    post = panel["post"].to_numpy() / base
    treatment = panel["group"].eq("D").to_numpy()
    train, test = train_test_split(np.arange(len(panel)), test_size=0.5, stratify=treatment, random_state=SEED)
    d, y = treatment[test], post[test]
    blocks = feature_blocks(panel.drop(columns=weekly.columns))
    variance = weekly.columns[weekly.columns.str.endswith("_weekly_sd_share")].tolist()
    flex = weekly.columns[~weekly.columns.str.endswith("_valid_weeks")].tolist()
    variants = {
        "volume": blocks["volume"],
        "weekly_variance": variance,
        "weekly_flex": flex,
        "weekly_flex_and_survey": flex + blocks["survey"],
        "survey": blocks["survey"],
        "volume_and_weekly_variance": blocks["volume"] + variance,
        "volume_and_weekly_flex": blocks["volume"] + flex,
        "original_profile": blocks["volume"] + blocks["shape"],
        "original_profile_and_weekly_flex": blocks["volume"] + blocks["shape"] + flex,
        "original_profile_and_survey": blocks["volume"] + blocks["shape"] + blocks["survey"],
        "original_profile_and_weekly_flex_and_survey": (
            blocks["volume"] + blocks["shape"] + flex + blocks["survey"]
        ),
    }
    results = {}
    for name, cols in variants.items():
        cate, m0, m1, e, tau0, tau1 = predict_xlearner(
            panel.iloc[train], panel.iloc[test], cols, post[train], treatment[train],
            return_stages=True, fit_model=fit_xgb,
        )
        e_dr, trend = crossfit_did(panel.iloc[test], cols, d, y - FLAT_RATE)
        dr = dr_did(d, y - FLAT_RATE, e_dr, trend)
        results[name] = {
            "features": cols,
            "xlearner_att_p_kwh": float(100 * cate[d].mean()),
            "dr_did_att_p_kwh": 100 * dr["estimate_gbp_day"],
            "dr_did_ci95_p_kwh": [100 * value for value in dr["ci95_gbp_day"]],
            "xlearner_outcome_control": regression(y[~d], m0[~d]),
            "xlearner_outcome_dynamic": regression(y[d], m1[d]),
            "xlearner_propensity": classification(d, e),
            "xlearner_pseudo_outcome_control": regression((y - m1)[~d], tau0[~d]),
            "xlearner_pseudo_outcome_dynamic": regression((m0 - y)[d], tau1[d]),
            "dr_did_propensity": classification(d, e_dr),
            "dr_did_control_change": regression((y - FLAT_RATE)[~d], trend[~d]),
        }
    return {
        "holdout": {"control": int((~d).sum()), "dynamic": int(d.sum())},
        "constant_propensity": classification(d, np.full(len(test), treatment[train].mean())),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
