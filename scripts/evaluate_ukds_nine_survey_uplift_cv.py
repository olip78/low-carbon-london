"""Estimate cumulative uplift using held-out scores for every complete-survey household."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_event_ate import SEED
from evaluate_ukds_nine_survey_uplift import DIRECTION, dr_scores, gain_curves, learn, load_sample, nuisance, plot_curves


def cross_validate(designs, y, treated, n_folds):
    scores = np.full_like(y, np.nan)
    rankings = {name: np.full_like(y, np.nan) for name in designs}
    seen = np.zeros(len(y), dtype=int)
    full = designs["history_and_nine_answers"]
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    for training, validation in folds.split(y, treated):
        seen[validation] += 1
        evaluation = nuisance(full.iloc[training], y[training], treated[training], full.iloc[validation])
        scores[validation] = dr_scores(y[validation], treated[validation], evaluation)
        for name, x in designs.items():
            predictions = learn(x.iloc[training], y[training], treated[training], x.iloc[validation])
            # Rank within each fold so each fitted model defines the same targeting fraction.
            oriented = rankdata(predictions * DIRECTION, axis=0, method="ordinal")
            rankings[name][validation] = (oriented - .5) / len(validation) * DIRECTION
    if not (seen == 1).all() or not np.isfinite(scores).all():
        raise ValueError("Each household must have exactly one valid out-of-fold AIPW score")
    if any(not np.isfinite(values).all() for values in rankings.values()):
        raise ValueError("Missing out-of-fold rankings")
    return {"folds": n_folds, "gain_curves": gain_curves(scores, rankings)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    designs, y, treated = load_sample(args.project)
    runs = [cross_validate(designs, y, treated, folds) for folds in (2, 3)]
    result = {"households": int(len(y)), "dynamic_households": int(treated.sum()), "seed": SEED,
              "ranking": "within-fold percentiles", "runs": runs}
    view = {**runs[0], "sensitivity_splits": runs[1:]}
    plot_curves(view, args.figure, panel_titles=["2-fold cross-validation", "3-fold cross-validation"])
    print(json.dumps(result, indent=2, allow_nan=False))
