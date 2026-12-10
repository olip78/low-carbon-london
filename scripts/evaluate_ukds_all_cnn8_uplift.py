"""Compare handcrafted, forecast-trained CNN-8, and combined features in report uplift models."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_cm_uplift import DIRECTION as CM_DIRECTION, OUTCOMES as CM_OUTCOMES, predict_events, sensitivity
from evaluate_ukds_event_ate import BOOTSTRAPS, SEED
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_rlearner import fit_fold
from evaluate_ukds_sb_temporal_uplift import KINDS, average_by_kind, leave_one_month, ranks_in_fold
from evaluate_ukds_sb_uplift import DIRECTION as SB_DIRECTION, OUTCOMES as SB_OUTCOMES, OUTER_FOLDS, learn, validation


PROFILE_NAMES = ("manual", "cnn8", "manual_plus_cnn8")
PROFILE_COMPARISONS = (("cnn8", "manual"), ("manual_plus_cnn8", "manual"),
                       ("manual_plus_cnn8", "cnn8"))
TARGETS = {
    "sb": {
        "full": ("x_learner", "r_household", "dr_learner", "causal_forest", "x_event_pooled",
                 "r_event_separate", "r_event_pooled", "forest_event_pooled"),
        "early": ("x_learner",),
        "late": ("x_learner",),
    },
    "cm": {period: ("x_learner", "causal_forest", "x_event")
           for period in ("full", "early", "late")},
}


def sb_fold(x, query, d, events, kinds, values, early, full_propensity):
    full_y = average_by_kind(values, kinds)
    full = learn(x, full_y, d, query, full_propensity, causal_forest=True)
    full.update(fit_fold(x, events, kinds, values, d, query, full_propensity, pooled_learners=False))
    full.update(fit_fold(x, events, kinds, values, d, query, full_propensity, pooled_learners=True))
    early_y = average_by_kind(values[:, early], kinds[early])
    early_propensity = nuisance(x, early_y, d, query)[2]
    early_fit = learn(x, early_y, d, query, early_propensity, x_only=True)
    return {"full": full, "early": early_fit, "late": early_fit}


def cm_fold(x, query, d, events, values, early, late, propensity):
    full_positions = np.arange(len(events))
    results = {}
    for period, positions in (("full", full_positions), ("early", early)):
        mean = values[:, positions].mean(axis=1)
        household_fit = learn(x, mean, d, query, propensity, causal_forest=True, x_only=True)
        event_fit = predict_events(x, values[:, positions], d, events[positions], query, events, propensity)
        results[period] = {**household_fit, "x_event": event_fit[:, positions].mean(axis=1)}
        if period == "early":
            results["late"] = {**household_fit, "x_event": event_fit[:, late].mean(axis=1)}
    return results


def run(bundle, mode, calendar):
    y = bundle[f"{mode}_y"]
    z = bundle[f"{mode}_z"]
    early, late = (bundle[f"{mode}_{period}"] for period in ("early", "late"))
    d = bundle["dynamic"]
    history = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    positions = {"full": np.arange(z.shape[0]), "early": early, "late": late}
    tie = np.random.default_rng(SEED).permutation(len(d))
    estimates = {period: {} for period in positions}
    ranks = {period: {} for period in positions}
    scores = np.full(y.shape, np.nan)
    direction = SB_DIRECTION if mode == "sb" else CM_DIRECTION
    keys = SB_OUTCOMES if mode == "sb" else CM_OUTCOMES

    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        assert not np.intersect1d(train, test).size
        cnn = pd.DataFrame(bundle[f"cnn_{fold}"]).add_prefix("cnn_")
        shapes = {"manual": history, "cnn8": cnn, "manual_plus_cnn8": history.join(cnn)}
        # Common scores always use the pre-trial handcrafted profile.
        flattened = y.reshape(len(d), -1)
        reference = nuisance(history.iloc[train], flattened[train], d[train], history.iloc[test])
        scores[test] = dr_scores(flattened[test], d[test], reference).reshape(y[test].shape)
        if mode == "sb":
            load = bundle["sb_history"]
            load_on_test = np.where(np.isfinite(load[test]), load[test], np.nanmedian(load[train], axis=0))
            ranks["full"].setdefault("historical_window_load", np.full((len(d), len(keys)), np.nan))[test] = (
                ranks_in_fold(load_on_test, tie[test]))
        for profile, x in shapes.items():
            train_x, query_x = x.iloc[train], x.iloc[test]
            e = reference[2] if profile == "manual" else nuisance(train_x, flattened[train], d[train], query_x)[2]
            if mode == "sb":
                results = sb_fold(train_x, query_x, d[train], z, bundle["sb_kind"], y[train], early, e)
            else:
                results = cm_fold(train_x, query_x, d[train], z, y[train], early, late, e)
            for period, values in results.items():
                assert set(values) == set(TARGETS[mode][period])
                for name, effect in values.items():
                    label = f"{name}__{profile}"
                    estimates[period].setdefault(label, np.full((len(d), len(keys)), np.nan))[test] = effect
                    ranks[period].setdefault(label, np.full((len(d), len(keys)), np.nan))[test] = (
                        ranks_in_fold(effect * direction, tie[test]))
            print(f"{mode.upper()} fold {fold}/{OUTER_FOLDS}, {profile} complete.", flush=True)

    def event_mean(selected):
        if mode == "sb":
            return average_by_kind(scores[:, selected], bundle["sb_kind"][selected])
        return scores[:, selected].mean(axis=1)

    for period in positions:
        assert all(np.isfinite(array).all() for array in (scores, *estimates[period].values(), *ranks[period].values()))
    output = {"households": calendar["households"], "calendar": calendar[f"{mode}_calendar"],
              "outer_folds": OUTER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
              "scores": "Common out-of-fold AIPW scores based on handcrafted consumption history only",
              "rankings": "Each model fitted with handcrafted history, forecast-trained CNN-8, or both",
              "intervals": "Paired household bootstrap conditional on fixed rankings, scores and events",
              "results": {}}
    for period, selected in positions.items():
        pairs = tuple((f"{model}__{left}", f"{model}__{right}")
                      for model in TARGETS[mode][period] for left, right in PROFILE_COMPARISONS)
        output["results"][period] = validation(event_mean(selected), ranks[period], estimates[period], d, tie,
                                                outcome_names=keys, direction=direction, paired_models=pairs)
    if mode == "sb":
        output["late_leave_one_month_out"] = {
            profile: leave_one_month(scores[:, late], bundle["sb_kind"][late], bundle["sb_months"][late],
                                     {"x_learner": ranks["late"][f"x_learner__{profile}"]}, tie)
            for profile in PROFILE_NAMES}
    else:
        days = bundle["cm_days"][late].tolist()
        blocks = [[days.index(day) for day in block] for block in calendar["cm_calendar"]["late_blocks"]]
        output["late_leave_one_block_out"] = {
            label: sensitivity(scores[:, late], rank, tie, blocks, days)
            for label, rank in ranks["late"].items()}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--mode", choices=TARGETS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = run(bundle, args.mode, json.loads((args.prepared / "calendar.json").read_text()))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
