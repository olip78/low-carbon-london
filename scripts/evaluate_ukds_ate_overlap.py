"""Reproduce the household propensity diagnostics for the reported ATE fits."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

from evaluate_ukds_event_ate import N_FOLDS, PROPENSITY_FLOOR, SEED
from evaluate_ukds_event_ate_benchmark import propensity_diagnostics
from evaluate_ukds_event_xgb_propensity import XGB_OPTIONS


def describe(frame, covariates, folds):
    treatment = frame.index.str.startswith("D")
    x = frame[covariates]
    e = np.full(len(frame), np.nan)
    for training, test in folds:
        train_x, test_x = x.iloc[training], x.iloc[test]
        encoder = ColumnTransformer([
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             list(train_x.select_dtypes(exclude=[np.number]).columns)),
            ("numeric", "passthrough", list(train_x.select_dtypes(include=[np.number]).columns)),
        ])
        train_x = encoder.fit_transform(train_x)
        test_x = encoder.transform(test_x)
        e[test] = XGBClassifier(**XGB_OPTIONS).fit(train_x, treatment[training]).predict_proba(test_x)[:, 1]
    if not np.isfinite(e).all():
        raise ValueError("Missing out-of-fold tariff predictions")
    return {"households": {"dynamic": int(treatment.sum()), "flat": int((~treatment).sum())},
            **propensity_diagnostics(e, treatment)}


def run(prepared):
    frame = pd.read_pickle(prepared / "features.pkl")
    config = json.loads((prepared / "calendar.json").read_text())
    with np.load(prepared / "fold-inputs.npz") as bundle:
        history = bundle["history_names"].tolist()
        common = frame.iloc[bundle["common_rows"]]
        complete = bundle["complete_answers"][bundle["common_rows"]]
        common_folds = [(bundle[f"train_{i}"], bundle[f"test_{i}"]) for i in range(1, N_FOLDS + 1)]
    positions = np.full(len(common), -1)
    positions[complete] = np.arange(complete.sum())
    complete_folds = [tuple(mapped[mapped >= 0] for mapped in (positions[train], positions[test]))
                      for train, test in common_folds]
    wide_folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    subsets = {
        "main_handcrafted": describe(common, history, common_folds),
        "wide_handcrafted": describe(frame, history, wide_folds.split(frame, frame.index.str.startswith("D"))),
        "complete_handcrafted": describe(common.loc[complete], history, complete_folds),
        "complete_handcrafted_survey": describe(common.loc[complete], history + config["core"], complete_folds),
    }
    return {"folds": N_FOLDS, "propensity_floor": PROPENSITY_FLOOR, "fits": subsets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.prepared), indent=2, allow_nan=False) + "\n")
