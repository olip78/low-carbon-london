"""Compare the four X-learner regressions to training-set means."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from evaluate_ukds_tariff_did import SEED, build_panel
from evaluate_ukds_xgb_flexibility import fit_xgb, regression
from evaluate_ukds_xlearner import predict_xlearner
from evaluate_ukds_xlearner_holdout import normalized_outcome


def compare(project):
    panel, _ = build_panel(project)
    panel, baseline_kwh = normalized_outcome(panel)
    weekly = pd.read_parquet(project / "data/processed/ukds-7857/baseline_weekly_flexibility.parquet")
    panel = panel.join(weekly, validate="one_to_one")
    specifications = json.loads((project / "output/eda/profile-feature-selection.json").read_bytes())["holdout"]
    y = panel["post"].to_numpy() / baseline_kwh
    d = panel["group"].eq("D").to_numpy()
    train, test = train_test_split(np.arange(len(panel)), test_size=0.5, stratify=d, random_state=SEED)
    treated, actual = d[test], y[test]
    results = {}
    for name in ("full", "selected"):
        means = []

        def fit(features, target, categories):
            means.append(float(np.mean(target)))
            return fit_xgb(features, target, categories)

        _, m0, m1, _, tau0, tau1 = predict_xlearner(
            panel.iloc[train], panel.iloc[test], specifications[name]["features"],
            y[train], d[train], return_stages=True, fit_model=fit,
        )
        mean_m0, mean_m1, mean_tau1, mean_tau0 = means
        stages = {
            "outcome_control": (actual, m0, ~treated, mean_m0),
            "outcome_dynamic": (actual, m1, treated, mean_m1),
            "pseudo_outcome_control": (actual - m1, tau0, ~treated, mean_tau0),
            "pseudo_outcome_dynamic": (m0 - actual, tau1, treated, mean_tau1),
        }
        results[name] = {}
        for stage, (target, prediction, mask, training_mean) in stages.items():
            xgb = regression(target[mask], prediction[mask])
            expected = specifications[name]["xlearner_" + stage]
            np.testing.assert_allclose(xgb["rmse_p_kwh"], expected["rmse_p_kwh"], atol=1e-12, rtol=0)
            results[name][stage] = {
                "test_households": int(mask.sum()),
                "training_mean_p_kwh": training_mean * 100,
                "xgboost": xgb,
                "training_mean": regression(target[mask], np.full(mask.sum(), training_mean)),
            }
    return {"train_households": len(train), "holdout_households": len(test), "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(compare(args.project), indent=2, allow_nan=False))
