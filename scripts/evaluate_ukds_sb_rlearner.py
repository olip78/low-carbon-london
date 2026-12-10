"""Compare household-level and pooled uplift models for London SB signals."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, SEED, START, interval
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance, prepare
from evaluate_ukds_sb_event_prediction import event_record
from evaluate_ukds_sb_uplift import (
    BOOST, DIRECTION, FOREST, GRID, INNER_FOLDS, OUTCOMES, OUTER_FOLDS, historical_load, learn, validation,
)


KINDS = ("sb_high", "sb_low")
MODELS = ("r_household", "r_event_separate", "r_event_pooled")
POOLED_MODELS = ("x_event_pooled", "forest_event_pooled")
HOUSEHOLD_MODELS = ("x_learner", "dr_learner", "causal_forest")
FOREST_BLOCKS = 20
HISTORY = "historical_window_load"


def folds(n):
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=SEED)


def fit_effect(x, y_residual, d_residual, occasions=1):
    # This weighted loss equals squared error on Y_residual - D_residual * tau.
    weights = d_residual**2
    return XGBRegressor(**BOOST).fit(
        x, y_residual / d_residual, sample_weight=weights / weights.mean() / occasions)


def expand(households, events):
    event_count, event_columns = events.shape
    household_count, household_columns = households.shape
    frame = np.empty((household_count, event_count, household_columns + event_columns), dtype=np.float32)
    frame[:, :, :household_columns] = households[:, None, :]
    frame[:, :, household_columns:] = events[None, :, :]
    return frame.reshape(household_count * event_count, -1)


def average_by_kind(values, kind):
    return np.column_stack([values[:, kind == label].mean(axis=1) for label in KINDS])


def fit_fold(x, events, kind, event_y, d, query, propensity, pooled_learners):
    residual_y = np.empty_like(event_y)
    residual_d = np.empty(len(d))
    if pooled_learners:
        imputed_effect = np.empty_like(event_y)
    for train, valid in folds(INNER_FOLDS).split(x, d):
        m0, m1, e = nuisance(x.iloc[train], event_y[train], d[train], x.iloc[valid])
        residual_y[valid] = event_y[valid] - ((1 - e[:, None]) * m0 + e[:, None] * m1)
        residual_d[valid] = d[valid].astype(float) - e
        if pooled_learners:
            imputed_effect[valid] = np.where(d[valid, None], event_y[valid] - m0, m1 - event_y[valid])

    transform = prepare(x)
    training = transform.fit_transform(x).astype(np.float32)
    test = transform.transform(query).astype(np.float32)
    if pooled_learners:
        return fit_pooled_learners(training, test, events, kind, d, propensity, imputed_effect, residual_y, residual_d)

    averaged = average_by_kind(residual_y, kind)
    household = np.column_stack([
        fit_effect(training, outcome, residual_d).predict(test) for outcome in averaged.T
    ])

    def event_predictions(mask):
        selected = events[mask]
        count = len(selected)
        model = fit_effect(expand(training, selected), residual_y[:, mask].ravel(),
                           np.repeat(residual_d, count), occasions=count)
        return model.predict(expand(test, selected)).reshape(len(test), count)

    # The event columns are identical in both specifications, except signal type
    # is constant inside each of the separate models.
    separate = np.column_stack([event_predictions(kind == label).mean(axis=1) for label in KINDS])
    pooled = average_by_kind(event_predictions(np.ones(len(events), dtype=bool)), kind)
    return dict(zip(MODELS, (household, separate, pooled), strict=True))


def fit_pooled_learners(training, test, events, kind, d, propensity, imputed, residual_y, residual_d):
    from econml.grf import CausalForest

    query = expand(test, events)
    n_events = len(events)
    x_predictions = []
    for group in (~d, d):
        target = imputed[group].ravel()
        model = XGBRegressor(**BOOST).fit(
            expand(training[group], events), target, sample_weight=np.full(len(target), 1 / n_events))
        x_predictions.append(model.predict(query).reshape(len(test), n_events))
    tau0, tau1 = x_predictions
    x_effect = propensity[:, None] * tau0 + (1 - propensity[:, None]) * tau1

    # Use one randomly chosen event per household in each block. This lets
    # EconML split tree structure and leaf estimation on distinct households.
    rng = np.random.default_rng(SEED)
    event_choices = np.argsort(rng.random((len(d), n_events)), axis=1)[:, :FOREST_BLOCKS]
    forest_effect = np.zeros(len(query))
    homes = np.arange(len(d))
    for block, choices in enumerate(event_choices.T):
        forest_config = {**FOREST, "n_estimators": FOREST["n_estimators"] // FOREST_BLOCKS,
                         "random_state": SEED + block}
        sample = np.column_stack((training, events[choices]))
        forest = CausalForest(**forest_config).fit(sample, residual_d, residual_y[homes, choices])
        forest_effect += forest.predict(query).ravel()
    forest_effect = forest_effect.reshape(len(test), n_events) / FOREST_BLOCKS

    return {POOLED_MODELS[0]: average_by_kind(x_effect, kind),
            POOLED_MODELS[1]: average_by_kind(forest_effect, kind)}


def cross_fit(x, y, d, events, kind, event_y, baseline, pooled_learners=False):
    scores = np.full_like(y, np.nan)
    names = (*POOLED_MODELS, *HOUSEHOLD_MODELS) if pooled_learners else MODELS
    predictions = {name: np.full_like(y, np.nan) for name in names}
    ranks = {name: np.full_like(y, np.nan) for name in (*names, HISTORY)}
    tie_break = np.random.default_rng(SEED).permutation(len(y))
    for fold, (train, test) in enumerate(folds(OUTER_FOLDS).split(x, d), start=1):
        fit = nuisance(x.iloc[train], y[train], d[train], x.iloc[test])
        scores[test] = dr_scores(y[test], d[test], fit)
        values = fit_fold(x.iloc[train], events, kind, event_y[train], d[train], x.iloc[test],
                          fit[2], pooled_learners)
        if pooled_learners:
            values.update(learn(x.iloc[train], y[train], d[train], x.iloc[test], fit[2], causal_forest=True))
        for name, value in values.items():
            predictions[name][test] = value
        benefit = {name: value * DIRECTION for name, value in values.items()}
        benefit[HISTORY] = np.where(np.isfinite(baseline[test]), baseline[test], np.nanmedian(baseline[train], axis=0))
        for name, value in benefit.items():
            ordered = np.lexsort((np.broadcast_to(tie_break[test, None], value.shape), value), axis=0)
            ranks[name][test] = (np.argsort(ordered, axis=0) + .5) / len(test)
        print(f"Completed household fold {fold}/{OUTER_FOLDS}", file=sys.stderr, flush=True)
    if not all(np.isfinite(value).all() for value in (scores, *predictions.values(), *ranks.values())):
        raise ValueError("Missing out-of-fold predictions")
    return scores, ranks, predictions, tie_break


def compare_pooling(scores, ranks, tie_break, pair=("r_event_pooled", "r_event_separate")):
    n = len(scores)
    weights = np.random.default_rng(SEED).multinomial(
        n, np.full(n, 1 / n), size=BOOTSTRAPS).astype(np.int16)
    counts = np.rint(n * GRID).astype(int)
    counts[5] = len(np.array_split(np.arange(n), 4)[0])
    result = {}
    for j, key in enumerate(OUTCOMES):
        benefit = scores[:, j] * DIRECTION[j]
        orders = [np.lexsort((tie_break, -ranks[name][:, j]))
                  for name in pair]
        points = np.zeros(len(GRID))
        draws = np.zeros((BOOTSTRAPS, len(GRID)))
        for k, count in enumerate(counts[1:-1], start=1):
            pooled, separate = orders[0][:count], orders[1][:count]
            points[k] = benefit[pooled].mean() - benefit[separate].mean()
            for sign, group in ((1, pooled), (-1, separate)):
                sampled = weights[:, group]
                draws[:, k] += sign * ((sampled @ benefit[group]) / sampled.sum(axis=1))
        result[key] = {"top_quarter_gain": interval(points[5], draws[:, 5]),
                       "qini_area_gain": interval(trapezoid(points * counts / n, GRID),
                                                   trapezoid(draws * counts / n, GRID, axis=1))}
    return result


def evaluate(project, pooled_learners=False):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/sb-uplift-causal-forest.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Event calendar differs from previous runs")

    readings = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(readings, events))
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    if counts != reference["households"] or history != reference["features"]:
        raise ValueError("Household sample or feature set differs from previous runs")

    records, responses, kinds = [], [], []
    for event, (meta, delta) in zip(events, iter_event_outcomes(readings.loc[:, frame.index], events), strict=True):
        if meta["kind"] in KINDS:
            kinds.append(meta["kind"])
            records.append({**event_record(meta, event)["attributes"], "high_price": int(meta["kind"] == KINDS[0])})
            responses.append(delta[0])
    attributes = pd.DataFrame(records)
    kind = np.array(kinds)
    event_y = np.array(responses).T
    y = frame[list(OUTCOMES)].to_numpy()
    np.testing.assert_allclose(average_by_kind(event_y, kind), y, atol=1e-10)
    event_features = attributes.to_numpy(dtype=np.float32)
    score, ranks, predictions, tie_break = cross_fit(
        frame[history], y, d, event_features, kind, event_y, historical_load(frame, events), pooled_learners)
    result = validation(score, ranks, predictions, d, tie_break)
    if pooled_learners:
        r_reference = json.loads((project / "output/eda/sb-rlearner.json").read_text())
        comparisons = {
            model: compare_pooling(score, ranks, tie_break, (model, baseline))
            for model, baseline in zip(POOLED_MODELS, ("x_learner", "causal_forest"), strict=True)
        }
    else:
        comparison = compare_pooling(score, ranks, tie_break)
    for outcome, values in result.items():
        previous = reference["results"][outcome]
        np.testing.assert_allclose(values["average_benefit"]["estimate"], previous["average_benefit"]["estimate"],
                                   atol=1e-10)
        if pooled_learners:
            for name in (*HOUSEHOLD_MODELS, HISTORY):
                np.testing.assert_allclose(values["rankings"][name]["qini"]["area"]["estimate"],
                                           previous["rankings"][name]["qini"]["area"]["estimate"], atol=1e-10)
            values["rankings"]["r_event_pooled"] = r_reference["results"][outcome]["rankings"]["r_event_pooled"]
            values["pooled_minus_household_model"] = {name: comp[outcome] for name, comp in comparisons.items()}
        else:
            values["rankings"].update({name: row for name, row in previous["rankings"].items() if name != HISTORY})
            values["pooled_minus_separate_event_models"] = comparison[outcome]
    return {"households": counts, "events": {name: int(np.sum(kind == name)) for name in KINDS},
            "features": history, "event_features": attributes.columns.tolist(),
            "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS, "bootstrap_draws": BOOTSTRAPS,
            "model": BOOST, "seed": SEED,
            **({"forest": FOREST, "forest_blocks": FOREST_BLOCKS, "events_per_household_per_block": 1}
               if pooled_learners else {}),
            "interval_method": "Paired household bootstrap with fixed out-of-fold rankings and AIPW scores; conditional on the calendar",
            "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--pooled-learners", action="store_true", help="Run pooled X-learner and causal forest")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project, args.pooled_learners), indent=2, allow_nan=False))
