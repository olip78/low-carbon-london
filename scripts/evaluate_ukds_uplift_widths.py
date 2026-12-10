"""Compare manual, CNN-8 and CNN-32 X-learners on the same household and event folds."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_cm_uplift import DIRECTION as CM_DIRECTION, OUTCOMES as CM_OUTCOMES
from evaluate_ukds_event_ate import BOOTSTRAPS, SEED, interval
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_temporal_uplift import average_by_kind, ranks_in_fold
from evaluate_ukds_sb_uplift import DIRECTION as SB_DIRECTION, OUTCOMES as SB_OUTCOMES, OUTER_FOLDS, learn, validation


WIDTH_KEYS = {"cnn8": ("cnn", 8), "cnn32": ("cnn32", 32)}
RECENT_KEYS = {"cnn8": ("cnn", 8), "recent_cnn8": ("recentcnn8", 8), "recent_cnn16": ("recentcnn16", 16)}
WIDTH_COMPARISONS = (("cnn32", "cnn8"), ("cnn32", "manual"), ("cnn8", "manual"))
RECENT_COMPARISONS = (("recent_cnn8", "cnn8"), ("recent_cnn16", "cnn8"),
                      ("recent_cnn16", "recent_cnn8"),
                      ("recent_cnn8", "manual"), ("recent_cnn16", "manual"))


def evaluate(bundle, mode, profile_keys, comparisons, validation_events=None, *, allow_missing_profiles=()):
    d = bundle["dynamic"]
    event_y = bundle[f"{mode}_y"]
    kinds = bundle["sb_kind"] if mode == "sb" else None
    if validation_events is not None:
        event_y = event_y[:, validation_events]
        if kinds is not None:
            kinds = kinds[validation_events]
    flat_y = event_y.reshape(len(d), -1)
    all_events = np.arange(event_y.shape[1])
    if validation_events is None:
        early = bundle[f"{mode}_early"]
        fit_periods = (("full", all_events), ("early", early))
        evaluation_periods = (*fit_periods, ("late", bundle[f"{mode}_late"]))
    else:
        fit_periods = evaluation_periods = (("validation", all_events),)
    manual = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    keys, direction = (SB_OUTCOMES, SB_DIRECTION) if mode == "sb" else (CM_OUTCOMES, CM_DIRECTION)
    tie = np.random.default_rng(SEED).permutation(len(d))
    ranks = {period: {} for period, _ in fit_periods}
    predictions = {period: {} for period in ranks}
    scores = np.full_like(event_y, np.nan)

    def average(values, selected):
        if mode == "sb":
            return average_by_kind(values[:, selected], kinds[selected])
        return values[:, selected].mean(axis=1)

    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        profiles = {"manual": manual}
        for name, (key, width) in profile_keys.items():
            features = bundle[f"{key}_{fold}"]
            assert features.shape == (len(d), width)
            assert not np.isinf(features).any()
            if name not in allow_missing_profiles:
                assert np.isfinite(features).all()
            profiles[name] = pd.DataFrame(features).add_prefix(key + "_")
        evaluation = nuisance(manual.iloc[train], flat_y[train], d[train], manual.iloc[test])
        scores[test] = dr_scores(flat_y[test], d[test], evaluation).reshape(event_y[test].shape)
        for period, selected in fit_periods:
            y = average(event_y, selected)
            for name, x in profiles.items():
                fit_x, test_x = x.iloc[train], x.iloc[test]
                e = nuisance(fit_x, y[train], d[train], test_x)[2]
                effect = learn(fit_x, y[train], d[train], test_x, e, x_only=True)["x_learner"]
                predictions[period].setdefault(name, np.full_like(y, np.nan))[test] = effect
                ranks[period].setdefault(name, np.full_like(y, np.nan))[test] = ranks_in_fold(effect * direction,
                                                                                           tie[test])
        print(f"{mode.upper()} fold {fold}/{OUTER_FOLDS} complete.", flush=True)
    if validation_events is None:
        predictions["late"], ranks["late"] = predictions["early"], ranks["early"]
    assert np.isfinite(scores).all()
    weights = np.random.default_rng(SEED).multinomial(len(d), np.full(len(d), 1 / len(d)),
                                                      size=BOOTSTRAPS).astype(np.int16)
    result = {}
    for period, selected in evaluation_periods:
        result[period] = validation(average(scores, selected), ranks[period], predictions[period], d, tie,
                                    outcome_names=keys, direction=direction, paired_models=comparisons)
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
            for profile, values in gaps.items():
                np.testing.assert_allclose(values[0], result[period][key]["rankings"][profile]["top_minus_bottom"]["estimate"])
            result[period][key]["paired_gaps"] = {
                f"{left}_minus_{right}": interval(gaps[left][0] - gaps[right][0], gaps[left][1] - gaps[right][1])
                for left, right in comparisons
            }
    return result


def compare_feature_validation(bundle, calendar):
    profiles = {f"cnn{width}": (f"recentcnn{width}", width) for width in (8, 16, 32)}
    contrastive = {f"contrastive{width}": (f"contrastive_{width}", width) for width in (8, 16)}
    available = [key for key, _ in contrastive.values() if f"{key}_1" in bundle]
    if available:
        if len(available) != len(contrastive):
            raise ValueError("Both contrastive widths are required")
        profiles.update(contrastive)
    comparisons = tuple((name, "manual") for name in profiles)
    # Select only events starting from January to April. No later outcomes reach any fitted model.
    selection = {}
    results = {}
    for mode in ("sb", "cm"):
        rows = calendar[f"{mode}_rows"]
        indices = [i for i, row in enumerate(rows) if "2013-01-01" <= row["day"] < "2013-05-01"]
        selection[mode] = [{key: rows[i][key] for key in ("day", "kind")} for i in indices]
        results[mode] = evaluate(bundle, mode, profiles, comparisons, validation_events=indices)["validation"]
    keys = ("sb_high_signal_kwh", "cm_signal_kwh")
    criterion = {
        name: float(np.mean([results[mode][key]["rankings"][name]["top_minus_bottom"]["estimate"]
                             for mode, key in zip(("sb", "cm"), keys, strict=True)]))
        for name in ("manual", *profiles)
    }
    return {
        "period": ["2013-01-01", "2013-04-30"],
        "reserved_period": ["2013-11-01", "2013-12-31"],
        "households": calendar["households"], "household_folds": OUTER_FOLDS,
        "validation_event_dates": selection,
        "outcome": "Observed event-window use or share, without reference subtraction",
        "intervals": "Paired household bootstrap on fixed out-of-fold predictions, scores and events",
        "selection_criterion": "Equal-weight average top-minus-bottom gap in kWh for SB high and CM high",
        "selection_scores": criterion,
        "selected": max(criterion, key=criterion.get),
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=("width", "recent"), default="width")
    parser.add_argument("--validation-only", action="store_true",
                        help="Select feature representations on January–April 2013, leaving the late outcomes untouched")
    args = parser.parse_args()
    profile_keys, comparisons = ((WIDTH_KEYS, WIDTH_COMPARISONS) if args.experiment == "width"
                                 else (RECENT_KEYS, RECENT_COMPARISONS))
    config = json.loads((args.prepared / "calendar.json").read_text())
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        if args.validation_only:
            output = compare_feature_validation(bundle, config)
            args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
            raise SystemExit(0)
        if args.experiment == "recent" and "recentcnn32_1" in bundle:
            profile_keys = {**profile_keys, "recent_cnn32": ("recentcnn32", 32)}
            comparisons = (*comparisons, ("recent_cnn32", "manual"), ("recent_cnn32", "cnn8"),
                           ("recent_cnn32", "recent_cnn8"), ("recent_cnn32", "recent_cnn16"))
        result = {mode: evaluate(bundle, mode, profile_keys, comparisons) for mode in ("sb", "cm")}
    output = {"experiment": args.experiment, "households": config["households"], "encoder_epochs": config["encoder_epochs"],
              "outer_folds": OUTER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
              "scores": "Common out-of-fold AIPW using handcrafted pre-trial features",
              "intervals": "Paired household bootstrap with the event calendar and fitted predictions held fixed",
              "calendars": {"sb": config["sb_calendar"], "cm": config["cm_calendar"]}, "results": result}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
