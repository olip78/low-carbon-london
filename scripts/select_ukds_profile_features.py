"""Rank profile features on training folds and evaluate a reduced set on the fixed holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split

from evaluate_ukds_tariff_did import FLAT_RATE, SEED, build_panel, dr_did
from evaluate_ukds_xgb_flexibility import classification, fit_xgb, regression
from evaluate_ukds_xlearner import predict_xlearner
from evaluate_ukds_xlearner_holdout import crossfit_did, feature_blocks, normalized_outcome


def select(frame, y, d, columns):
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED).split(frame, d))
    ranks = []
    for train, valid in folds:
        scores = []
        for group in (False, True):
            tr, va = train[d[train] == group], valid[d[valid] == group]
            model = fit_xgb(frame.iloc[tr][columns], y[tr], [])
            perm = permutation_importance(model, frame.iloc[va][columns], y[va],
                                          scoring="neg_mean_absolute_error", n_repeats=3, random_state=SEED)
            scores.append(100 * perm.importances_mean)
        ranks.append(scores)
    by_group = np.mean(ranks, axis=0)
    ranking = np.argsort(-by_group.mean(axis=0), kind="stable")
    ranked = [columns[i] for i in ranking]
    profiles = {k: (ranked[:k] if k < len(columns) else columns) for k in (5, 10, 20, len(columns))}
    cv = {}
    for k, chosen in profiles.items():
        errors = []
        for train, valid in folds:
            for group in (False, True):
                tr, va = train[d[train] == group], valid[d[valid] == group]
                pred = fit_xgb(frame.iloc[tr][chosen], y[tr], []).predict(frame.iloc[va][chosen])
                errors.append(regression(y[va], pred)["mae_p_kwh"])
        cv[k] = float(np.mean(errors))
    best = min(cv, key=cv.get)
    return profiles[best], cv, [
        {"feature": columns[i], "control_delta_mae": float(by_group[0, i]),
         "dynamic_delta_mae": float(by_group[1, i]), "mean_delta_mae": float(by_group[:, i].mean())}
        for i in ranking
    ]


def evaluate(project):
    panel, _ = build_panel(project)
    weekly = pd.read_parquet(project / "data/processed/ukds-7857/baseline_weekly_flexibility.parquet")
    panel, base = normalized_outcome(panel)
    blocks = feature_blocks(panel)
    columns = blocks["volume"] + blocks["shape"] + [c for c in weekly if not c.endswith("_valid_weeks")]
    panel = panel.join(weekly, validate="one_to_one")
    y = panel["post"].to_numpy() / base
    d = panel["group"].eq("D").to_numpy()
    train, test = train_test_split(np.arange(len(panel)), test_size=0.5, stratify=d, random_state=SEED)
    fit, holdout = panel.iloc[train], panel.iloc[test]
    selected, cv, importance = select(fit, y[train], d[train], columns)
    results = {}
    for name, cols in (("full", columns), ("selected", selected)):
        cate, m0, m1, e, tau0, tau1 = predict_xlearner(
            fit, holdout, cols, y[train], d[train], return_stages=True, fit_model=fit_xgb,
        )
        t, outcome = d[test], y[test]
        delta = outcome - FLAT_RATE
        e_dr, trend = crossfit_did(holdout, cols, t, delta)
        dr = dr_did(t, delta, e_dr, trend)
        results[name] = {
            "features": cols,
            "xlearner_outcome_control": regression(outcome[~t], m0[~t]),
            "xlearner_outcome_dynamic": regression(outcome[t], m1[t]),
            "xlearner_pseudo_outcome_control": regression((outcome - m1)[~t], tau0[~t]),
            "xlearner_pseudo_outcome_dynamic": regression((m0 - outcome)[t], tau1[t]),
            "xlearner_propensity": classification(t, e),
            "dr_did_propensity": classification(t, e_dr),
            "dr_did_control_change": regression(delta[~t], trend[~t]),
            "xlearner_att_p_kwh": float(100 * cate[t].mean()),
            "dr_did_att_p_kwh": 100 * dr["estimate_gbp_day"],
        }
    return {"train_households": len(train), "holdout_households": len(test),
            "training_cv_mae_by_count": cv, "permutation_importance": importance, "holdout": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
