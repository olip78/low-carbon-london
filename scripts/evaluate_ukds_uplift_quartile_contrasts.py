"""Paired comparisons of X-learner top-to-bottom quartile effects."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_all_cnn8_uplift import PROFILE_COMPARISONS
from evaluate_ukds_cm_uplift import DIRECTION as CM_DIRECTION, OUTCOMES as CM_OUTCOMES
from evaluate_ukds_event_ate import BOOTSTRAPS, SEED, interval
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_temporal_uplift import average_by_kind, ranks_in_fold
from evaluate_ukds_sb_uplift import DIRECTION as SB_DIRECTION, OUTCOMES as SB_OUTCOMES, OUTER_FOLDS, learn


def evaluate(bundle, mode):
    d = bundle["dynamic"]
    event_y = bundle[f"{mode}_y"]
    flat_y = event_y.reshape(len(d), -1)
    early = bundle[f"{mode}_early"]
    late = bundle[f"{mode}_late"]
    manual = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    keys, direction = (SB_OUTCOMES, SB_DIRECTION) if mode == "sb" else (CM_OUTCOMES, CM_DIRECTION)
    tie = np.random.default_rng(SEED).permutation(len(d))
    ranks = {period: {} for period in ("full", "late")}
    scores = np.full_like(event_y, np.nan)

    def average(values, selected):
        if mode == "sb":
            return average_by_kind(values[:, selected], bundle["sb_kind"][selected])
        return values[:, selected].mean(axis=1)

    all_events = np.arange(event_y.shape[1])
    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        cnn = pd.DataFrame(bundle[f"cnn_{fold}"]).add_prefix("cnn_")
        profiles = {"manual": manual, "cnn8": cnn, "manual_plus_cnn8": manual.join(cnn)}
        evaluation = nuisance(manual.iloc[train], flat_y[train], d[train], manual.iloc[test])
        scores[test] = dr_scores(flat_y[test], d[test], evaluation).reshape(event_y[test].shape)
        for period, selected in (("full", all_events), ("late", early)):
            y = average(event_y, selected)
            for name, x in profiles.items():
                fit_x, test_x = x.iloc[train], x.iloc[test]
                e = nuisance(fit_x, y[train], d[train], test_x)[2]
                effect = learn(fit_x, y[train], d[train], test_x, e, x_only=True)["x_learner"]
                ranks[period].setdefault(name, np.full_like(y, np.nan))[test] = ranks_in_fold(effect * direction,
                                                                                           tie[test])
    assert np.isfinite(scores).all()
    weights = np.random.default_rng(SEED).multinomial(len(d), np.full(len(d), 1 / len(d)),
                                                      size=BOOTSTRAPS).astype(np.int16)
    result = {}
    for period, selected in (("full", all_events), ("late", late)):
        result[period] = {}
        for j, key in enumerate(keys):
            benefit = average(scores, selected)[:, j] * direction[j]
            gaps = {}
            for profile, rank in ranks[period].items():
                assert np.isfinite(rank).all()
                ordered = np.lexsort((tie, -rank[:, j]))
                quarters = np.array_split(ordered, 4)
                top, bottom = quarters[0], quarters[-1]
                point = benefit[top].mean() - benefit[bottom].mean()
                top_weights, bottom_weights = weights[:, top], weights[:, bottom]
                draws = top_weights @ benefit[top] / top_weights.sum(axis=1)
                draws -= bottom_weights @ benefit[bottom] / bottom_weights.sum(axis=1)
                gaps[profile] = (point, draws)
            result[period][key] = {
                "gaps": {profile: interval(*values) for profile, values in gaps.items()},
                "paired_gaps": {f"{left}_minus_{right}": interval(gaps[left][0] - gaps[right][0],
                                                                 gaps[left][1] - gaps[right][1])
                                for left, right in PROFILE_COMPARISONS},
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = {mode: evaluate(bundle, mode) for mode in ("sb", "cm")}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
