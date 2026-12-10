"""Rank households with CNN-16 and validate with separately fitted handcrafted AIPW scores."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_all_cnn8_uplift import cm_fold, sb_fold
from evaluate_ukds_cm_uplift import DIRECTION as CM_DIRECTION, OUTCOMES as CM_OUTCOMES, sensitivity
from evaluate_ukds_event_ate import BOOTSTRAPS, SEED
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_temporal_uplift import average_by_kind, leave_one_month, ranks_in_fold
from evaluate_ukds_sb_uplift import DIRECTION as SB_DIRECTION, OUTCOMES as SB_OUTCOMES, OUTER_FOLDS, validation


def compare(bundle, mode, calendar):
    y = bundle[f"{mode}_y"]
    d = bundle["dynamic"]
    z = bundle[f"{mode}_z"]
    early, late = (bundle[f"{mode}_{period}"] for period in ("early", "late"))
    history = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    positions = {"full": np.arange(len(z)), "early": early, "late": late}
    tie = np.random.default_rng(SEED).permutation(len(d))
    estimates = {period: {} for period in positions}
    ranks = {period: {} for period in positions}
    scores = np.full(y.shape, np.nan)
    direction, keys = (SB_DIRECTION, SB_OUTCOMES) if mode == "sb" else (CM_DIRECTION, CM_OUTCOMES)
    flattened = y.reshape(len(d), -1)

    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        assert not np.intersect1d(train, test).size
        cnn = pd.DataFrame(bundle[f"recentcnn16_{fold}"]).add_prefix("cnn_")
        assert cnn.shape == (len(d), 16) and np.isfinite(cnn).all().all()
        reference = nuisance(history.iloc[train], flattened[train], d[train], history.iloc[test])
        scores[test] = dr_scores(flattened[test], d[test], reference).reshape(y[test].shape)
        train_x, query_x = cnn.iloc[train], cnn.iloc[test]
        ranking_propensity = nuisance(train_x, flattened[train], d[train], query_x)[2]
        if mode == "sb":
            results = sb_fold(train_x, query_x, d[train], z, bundle["sb_kind"], y[train], early, ranking_propensity)
            load = bundle["sb_history"]
            load_on_test = np.where(np.isfinite(load[test]), load[test], np.nanmedian(load[train], axis=0))
            ranks["full"].setdefault("historical_window_load", np.full((len(d), len(keys)), np.nan))[test] = (
                ranks_in_fold(load_on_test, tie[test]))
        else:
            results = cm_fold(train_x, query_x, d[train], z, y[train], early, late, ranking_propensity)
        for period, values in results.items():
            for name, effect in values.items():
                estimates[period].setdefault(name, np.full((len(d), len(keys)), np.nan))[test] = effect
                ranks[period].setdefault(name, np.full((len(d), len(keys)), np.nan))[test] = (
                    ranks_in_fold(effect * direction, tie[test]))
        print(f"{mode.upper()} fold {fold}/{OUTER_FOLDS} complete.", flush=True)

    def event_mean(selected):
        if mode == "sb":
            return average_by_kind(scores[:, selected], bundle["sb_kind"][selected])
        return scores[:, selected].mean(axis=1)

    for period in positions:
        assert all(np.isfinite(arr).all() for arr in (scores, *estimates[period].values(), *ranks[period].values()))
    np.testing.assert_equal(ranks["early"]["x_learner"], ranks["late"]["x_learner"])
    output = {"households": calendar["households"], "calendar": calendar[f"{mode}_calendar"],
              "outer_folds": OUTER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
              "scores": "Common out-of-fold AIPW using 206 handcrafted pre-trial features. Logistic propensity and ridge outcome models.",
              "rankings": "Same forecast-trained CNN-16 as for the main ATE comparison, plus event attributes in pooled models.",
              "intervals": "Paired household bootstrap conditional on fixed rankings, scores and events", "results": {}}
    for period, selected in positions.items():
        event_model = "x_event_pooled" if mode == "sb" else "x_event"
        pairs = ((event_model, "x_learner"),) if event_model in ranks[period] else ()
        output["results"][period] = validation(event_mean(selected), ranks[period], estimates[period], d, tie,
                                                outcome_names=keys, direction=direction, paired_models=pairs)
    if mode == "sb":
        output["late_leave_one_month_out"] = leave_one_month(
            scores[:, late], bundle["sb_kind"][late], bundle["sb_months"][late],
            {"x_learner": ranks["late"]["x_learner"]}, tie)
    else:
        days = bundle["cm_days"][late].tolist()
        blocks = [[days.index(day) for day in block] for block in calendar["cm_calendar"]["late_blocks"]]
        output["late_leave_one_block_out"] = {
            name: sensitivity(scores[:, late], rank, tie, blocks, days) for name, rank in ranks["late"].items()}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--mode", choices=("sb", "cm"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = compare(bundle, args.mode, json.loads((args.prepared / "calendar.json").read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
