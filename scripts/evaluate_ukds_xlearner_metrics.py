"""Measure the internal models of both estimators on the common holdout."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split

from evaluate_ukds_tariff_did import FLAT_RATE, SEED, build_panel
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


def evaluate(project):
    panel, _ = build_panel(project)
    panel, base = normalized_outcome(panel)
    post = panel["post"].to_numpy() / base
    treatment = panel["group"].eq("D").to_numpy()
    train, test = train_test_split(np.arange(len(panel)), test_size=0.5, stratify=treatment, random_state=SEED)
    d, y = treatment[test], post[test]
    blocks = feature_blocks(panel)
    results = {}
    for size in range(1, len(blocks) + 1):
        for names in combinations(blocks, size):
            cols = [col for name in names for col in blocks[name]]
            cate, m0, m1, e, tau0, tau1 = predict_xlearner(
                panel.iloc[train], panel.iloc[test], cols, post[train], treatment[train], return_stages=True
            )
            e_dr, trend = crossfit_did(panel.iloc[test], cols, d, y - FLAT_RATE)
            results["_and_".join(names)] = {
                "xlearner_att_p_kwh": float(100 * cate[d].mean()),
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
