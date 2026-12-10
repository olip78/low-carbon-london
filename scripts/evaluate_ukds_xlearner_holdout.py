"""Validate held-out X-learner rankings for savings per baseline kWh."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_tariff_did import (
    CATEGORICAL_SURVEY,
    FLAT_RATE,
    N_FOLDS,
    NUMERIC_SURVEY,
    SEED,
    build_panel,
    difference,
    dr_did,
    estimate,
    fit_nuisances,
)
from evaluate_ukds_xlearner import predict_xlearner


MIN_BASELINE_KWH_DAY = 0.1


def normalized_outcome(panel):
    baseline_kwh = panel["pre"] / FLAT_RATE
    keep = baseline_kwh.ge(MIN_BASELINE_KWH_DAY)
    baseline_kwh = baseline_kwh.loc[keep].to_numpy()
    return panel.loc[keep].copy(), baseline_kwh


def in_pence_per_kwh(result):
    return {
        "estimate_p_kwh": 100 * result["estimate_gbp_day"],
        "se_p_kwh": 100 * result["se_gbp_day"],
        "ci95_p_kwh": [100 * value for value in result["ci95_gbp_day"]],
    }


def crossfit_did(panel, columns, treated, delta):
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(panel, treated))
    return fit_nuisances(panel, columns, treated, delta, folds)


def test_ranking(panel, baseline_kwh, outcomes, columns, treated, *, aggregate_only=False):
    indices = np.arange(len(panel))
    train, test = train_test_split(indices, test_size=0.5, stratify=treated, random_state=SEED)
    ranked, _, _, _ = predict_xlearner(
        panel.iloc[train], panel.iloc[test], columns, outcomes[train], treated[train],
    )
    holdout = panel.iloc[test]
    d = treated[test]
    delta = outcomes[test] - FLAT_RATE
    e, trend = crossfit_did(holdout, columns, d, delta)

    if aggregate_only:
        dr = dr_did(d, delta, e, trend)
        # Subtract predicted savings from the treated residuals to estimate the paired difference.
        gap = dr_did(d, delta, e, trend - d * ranked)
        return {
            "train_households": len(train),
            "test_households": len(test),
            "test_treated": int(d.sum()),
            "xlearner_att_p_kwh": float(100 * ranked[d].mean()),
            "dr_did_att": in_pence_per_kwh(dr),
            "dr_did_minus_xlearner": in_pence_per_kwh(gap),
        }

    # Rank by the out-of-sample CATE alone. The holdout outcomes never define groups.
    order = np.argsort(ranked, kind="stable")
    ranking_groups = {}
    for name, indices_in_group in zip(("low", "middle", "high"), np.array_split(order, 3)):
        group_indices = indices_in_group
        estimate_raw = dr_did(d[group_indices], delta[group_indices], e[group_indices], trend[group_indices])
        ranking_groups[name] = {
            "households": int(len(group_indices)),
            "treated_households": int(d[group_indices].sum()),
            "mean_baseline_kwh_day": float(baseline_kwh[test][group_indices].mean()),
            "mean_predicted_p_kwh_among_treated": float(100 * ranked[group_indices][d[group_indices]].mean()),
            "heldout_dr_did": {
                **in_pence_per_kwh(estimate_raw),
                "overlap": estimate_raw["overlap"],
            },
        }

    high = ranking_groups["high"]["heldout_dr_did"]
    low = ranking_groups["low"]["heldout_dr_did"]
    gap = estimate((high["estimate_p_kwh"] - low["estimate_p_kwh"]) / 100,
                   np.hypot(high["se_p_kwh"], low["se_p_kwh"]) / 100)
    return {
        "train_households": len(train),
        "test_households": len(test),
        "test_treated": int(d.sum()),
        "groups": ranking_groups,
        "high_minus_low": in_pence_per_kwh(gap),
    }


def feature_blocks(panel):
    profiles = select_variants(panel)
    return {
        "volume": ["pre", *profiles["volume"]],
        "shape": profiles["shape"],
        "survey": [*CATEGORICAL_SURVEY, *NUMERIC_SURVEY],
    }


def compare_feature_sets(panel, baseline_kwh, outcomes, treated, blocks):
    results = {}
    for size in range(1, len(blocks) + 1):
        for names in combinations(blocks, size):
            columns = [column for name in names for column in blocks[name]]
            results["_and_".join(names)] = test_ranking(
                panel, baseline_kwh, outcomes, columns, treated, aggregate_only=True,
            )
    return {
        "min_baseline_kwh_day": MIN_BASELINE_KWH_DAY,
        "seed": SEED,
        "folds_for_did": N_FOLDS,
        "feature_blocks": blocks,
        "results": results,
    }


def evaluate(full_panel, *, aggregate_only=False, feature_sets=False):
    panel, baseline_kwh = normalized_outcome(full_panel)
    treated = panel["group"].eq("D").to_numpy()
    outcomes = panel["post"].to_numpy() / baseline_kwh
    delta = outcomes - FLAT_RATE
    blocks = feature_blocks(panel)
    if feature_sets:
        return compare_feature_sets(panel, baseline_kwh, outcomes, treated, blocks)
    columns = [column for block in blocks.values() for column in block]
    if aggregate_only:
        return {
            "min_baseline_kwh_day": MIN_BASELINE_KWH_DAY,
            "seed": SEED,
            "folds_for_did": N_FOLDS,
            "holdout": test_ranking(panel, baseline_kwh, outcomes, columns, treated, aggregate_only=True),
        }
    e, trend = crossfit_did(panel, columns, treated, delta)
    ordinary = difference(delta[~treated], delta[treated])
    adjusted = dr_did(treated, delta, e, trend)
    return {
        "min_baseline_kwh_day": MIN_BASELINE_KWH_DAY,
        "removed_for_low_baseline": int(len(full_panel) - len(panel)),
        "households": len(panel),
        "treated": int(treated.sum()),
        "seed": SEED,
        "folds_for_did": N_FOLDS,
        "features": columns,
        "full_panel_plain_did": in_pence_per_kwh(ordinary),
        "full_panel_dr_did": in_pence_per_kwh(adjusted),
        "holdout": test_ranking(panel, baseline_kwh, outcomes, columns, treated),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--aggregate-only", action="store_true", help="Compare the two ATTs on the whole holdout")
    mode.add_argument("--feature-sets", action="store_true", help="Compare all combinations of feature blocks")
    args = parser.parse_args()
    panel, _ = build_panel(args.project)
    result = evaluate(panel, aggregate_only=args.aggregate_only, feature_sets=args.feature_sets)
    print(json.dumps(result, indent=2, allow_nan=False))

