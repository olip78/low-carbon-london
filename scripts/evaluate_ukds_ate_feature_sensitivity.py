"""Compare three representations using paired AIPW on observed event-window outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import boosted_fold
from evaluate_ukds_cnn16_ate import population
from evaluate_ukds_event_ate import BOOTSTRAPS, N_FOLDS, POOLED, PROPENSITY_FLOOR, SEED, estimating_terms, interval

PROFILES = ("handcrafted", "cnn16", "contrastive16")


def run(bundle):
    sb, cm = bundle["sb_y"], bundle["cm_y"]
    y = np.column_stack((sb[:, bundle["sb_kind"] == "sb_high"].mean(axis=1),
                         sb[:, bundle["sb_kind"] == "sb_low"].mean(axis=1), cm.mean(axis=1)))
    d = bundle["dynamic"]
    history = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    scores = np.full((len(PROFILES), *y.shape), np.nan)
    for fold in range(1, N_FOLDS + 1):
        train, test = (bundle[f"{part}_{fold}"] for part in ("train", "test"))
        assert not np.intersect1d(train, test).size
        features = (history, pd.DataFrame(bundle[f"recentcnn16_{fold}"]),
                    pd.DataFrame(bundle[f"contrastive_16_{fold}"]))
        for j, x in enumerate(features):
            m0, m1, e = boosted_fold(x.iloc[train], y[train], d[train], x.iloc[test])
            gap, correction, *_ = estimating_terms(y[test], d[test], m0, m1, e, PROPENSITY_FLOOR)
            scores[j, test] = gap + correction
        print(f"AIPW sensitivity fold {fold}/{N_FOLDS}.", flush=True)
    assert np.isfinite(scores).all()
    point = scores.mean(axis=1)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(d == treatment) for treatment in (False, True)]
    draws = np.empty((BOOTSTRAPS, *point.shape))
    for j in range(BOOTSTRAPS):
        selected = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
        draws[j] = scores[:, selected].mean(axis=1)
    results = {}
    for j, key in enumerate(POOLED):
        results[key] = {
            "aipw": {profile: interval(point[i, j], draws[:, i, j]) for i, profile in enumerate(PROFILES)},
            "difference_from_handcrafted": {
                profile: interval(point[i, j] - point[0, j], draws[:, i, j] - draws[:, 0, j])
                for i, profile in enumerate(PROFILES) if i
            },
        }
    return {"households": population(d), "estimator": "AIPW with cross-fitted XGBoost nuisances",
            "outcome": "Observed event-window load or share", "folds": N_FOLDS,
            "bootstrap_draws": BOOTSTRAPS, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.fold_inputs) as bundle:
        result = run(bundle)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
