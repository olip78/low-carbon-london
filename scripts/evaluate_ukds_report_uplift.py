"""Evaluate household uplift rankings on full-calendar and late London events."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_event_ate import BOOTSTRAPS, PROPENSITY_FLOOR, SEED
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance, prepare
from evaluate_ukds_sb_rlearner import fit_effect
from evaluate_ukds_sb_temporal_uplift import ranks_in_fold
from evaluate_ukds_sb_uplift import INNER_FOLDS, OUTER_FOLDS, learn, validation

OUTCOMES = ("sb_high_signal_kwh", "sb_low_signal_kwh", "cm_signal_kwh")
DIRECTION = np.array([-1, 1, -1])
KINDS = ("sb_high", "sb_low", "cm")
PERIODS = {
    "full": ("2013-01-01", "2014-01-01"),
    "training": ("2013-01-01", "2013-11-01"),
    "late": ("2013-11-01", "2014-01-01"),
}


def mean_by_signal(values, kinds, selected):
    return np.column_stack([values[:, selected & (kinds == kind)].mean(axis=1) for kind in KINDS])


def fit_r_learner(x, y, d, query):
    y_residual = np.empty_like(y)
    d_residual = np.empty(len(d))
    folds = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(x, d):
        m0, m1, e = nuisance(x.iloc[train], y[train], d[train], x.iloc[test])
        y_residual[test] = y[test] - (1 - e[:, None]) * m0 - e[:, None] * m1
        d_residual[test] = d[test] - e
    transform = prepare(x)
    training = transform.fit_transform(x)
    testing = transform.transform(query)
    return np.column_stack([fit_effect(training, outcome, d_residual).predict(testing)
                            for outcome in y_residual.T])


def evaluate(bundle, calendar):
    d = bundle["dynamic"]
    assert d.dtype == np.bool_
    manual = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    rows = calendar["sb_rows"] + calendar["cm_rows"]
    kinds = np.array([row["kind"] for row in rows])
    days = np.array([row["day"] for row in rows])
    assert np.array_equal(kinds[:len(bundle["sb_kind"])], bundle["sb_kind"])
    assert np.array_equal(days[-len(bundle["cm_days"]):], bundle["cm_days"])
    stages = {name: (days >= lo) & (days < hi) for name, (lo, hi) in PERIODS.items()}
    if ((stages["training"] & stages["late"]).any()
            or not np.array_equal(stages["training"] | stages["late"], stages["full"])):
        raise ValueError("The training and test periods must partition the event calendar")
    y = np.column_stack((bundle["sb_y"], bundle["cm_y"][:, :, 0]))
    assert y.shape == (len(d), len(rows)) and np.isfinite(y).all()

    full = mean_by_signal(y, kinds, stages["full"])
    training_outcomes = mean_by_signal(y, kinds, stages["training"])
    late = mean_by_signal(y, kinds, stages["late"])
    full_predictions = {}
    late_predictions = {}
    full_scores = np.full_like(full, np.nan)
    late_scores = np.full_like(late, np.nan)
    propensity = np.full(len(d), np.nan)
    tie = np.random.default_rng(SEED).permutation(len(d))
    fold_indices = np.full(len(d), -1)

    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        assert not np.intersect1d(train, test).size and np.all(fold_indices[test] < 0)
        fold_indices[test] = fold
        x_train, x_test = manual.iloc[train], manual.iloc[test]
        full_fit = nuisance(x_train, full[train], d[train], x_test)
        propensity[test] = full_fit[2]
        full_scores[test] = dr_scores(full[test], d[test], full_fit)
        # Late outcomes from other households only fit the evaluation model.
        late_fit = nuisance(x_train, late[train], d[train], x_test)
        late_scores[test] = dr_scores(late[test], d[test], late_fit)
        estimates = learn(x_train, full[train], d[train], x_test, full_fit[2], causal_forest=True)
        estimates["r_learner"] = fit_r_learner(x_train, full[train], d[train], x_test)
        for label, estimate in estimates.items():
            full_predictions.setdefault(label, np.full_like(full, np.nan))[test] = estimate

        profiles = {"manual": manual,
                    "cnn16": pd.DataFrame(bundle[f"recentcnn16_{fold}"]).add_prefix("cnn_"),
                    "contrastive16": pd.DataFrame(bundle[f"contrastive_16_{fold}"]).add_prefix("contrastive_")}
        for label, profile in profiles.items():
            train_x, test_x = profile.iloc[train], profile.iloc[test]
            e = nuisance(train_x, training_outcomes[train], d[train], test_x)[2]
            prediction = learn(train_x, training_outcomes[train], d[train], test_x, e, x_only=True)["x_learner"]
            late_predictions.setdefault(label, np.full_like(late, np.nan))[test] = prediction
        print(f"Finished household fold {fold} of {OUTER_FOLDS}.", flush=True)

    def evaluate_predictions(scores, predictions, **kwargs):
        assert np.isfinite(scores).all() and (fold_indices > 0).all()
        ranks = {label: np.full_like(scores, np.nan) for label in predictions}
        for label, values in predictions.items():
            assert np.isfinite(values).all()
            for fold in range(1, OUTER_FOLDS + 1):
                mask = fold_indices == fold
                ranks[label][mask] = ranks_in_fold(values[mask] * DIRECTION, tie[mask])
        return validation(scores, ranks, predictions, d, tie, outcome_names=OUTCOMES,
                          direction=DIRECTION, **kwargs)

    print("Bootstrapping the full-calendar rankings.", flush=True)
    full_results = evaluate_predictions(full_scores, full_predictions)
    print("Bootstrapping the late rankings and paired feature contrasts.", flush=True)
    late_results = evaluate_predictions(late_scores, late_predictions,
                                        paired_models=(("cnn16", "manual"), ("contrastive16", "manual")))
    # Report the DR benchmark only for SB low.
    for outcome in (OUTCOMES[0], OUTCOMES[2]):
        full_results[outcome]["rankings"].pop("dr_learner")
        full_results[outcome]["paired_forest_minus_learner"].pop("dr_learner")
    safe_e = np.clip(propensity, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    correction_weight = np.where(d, 1 / safe_e, 1 / (1 - safe_e))
    low = full_scores[:, 1]
    diagnostic = {
        "probability_range": [float(propensity.min()), float(propensity.max())],
        "floor": PROPENSITY_FLOOR,
        "scores_clipped": int(np.count_nonzero(safe_e != propensity)),
        "treated_weight_quantiles_50_95_99_100": np.quantile(correction_weight[d], [.50, .95, .99, 1]).tolist(),
        "low_price_score_quantiles_01_50_99": np.quantile(low, [.01, .50, .99]).tolist(),
        "low_price_score_sd": float(low.std(ddof=1)),
    }
    return {
        "households": calendar["households"], "outer_folds": OUTER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
        "outcome": "Observed event-window kWh, without reference subtraction",
        "event_dates": {period: {kind: days[mask & (kinds == kind)].tolist() for kind in KINDS}
                        for period, mask in stages.items()},
        "intervals": "Paired household bootstrap with fixed rankings, scores and dates",
        "full": full_results, "late": late_results, "dr_diagnostics": diagnostic,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calendar = json.loads((args.prepared / "calendar.json").read_text())
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = evaluate(bundle, calendar)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
