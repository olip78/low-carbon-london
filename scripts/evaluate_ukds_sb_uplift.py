"""Compare uplift models on held-out London households."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import trapezoid
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBRegressor

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, PROPENSITY_FLOOR, SEED, START, estimating_terms, interval,
)
from evaluate_ukds_event_ate_benchmark import propensity_diagnostics
from evaluate_ukds_event_xgb_propensity import balance_summary
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_load_did import london_start
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance, prepare
from evaluate_ukds_sb_event_prediction import HOLIDAYS


OUTCOMES = ("sb_high_signal_kwh", "sb_low_signal_kwh")
DIRECTION = np.array([-1, 1])
OUTER_FOLDS = 5
INNER_FOLDS = 3
NAMES = ("x_learner", "dr_learner", "historical_window_load")
FOREST = dict(n_estimators=400, max_samples=.45, max_features=.33, min_samples_leaf=15,
              min_var_fraction_leaf=.1, honest=True, inference=False, n_jobs=2, random_state=SEED)
GRID = np.linspace(0, 1, 21)
BOOST = dict(n_estimators=120, max_depth=2, learning_rate=.04, reg_lambda=12,
             min_child_weight=12, n_jobs=2, random_state=SEED)


def historical_load(frame, events):
    result = []
    for kind in ("sb_high", "sb_low"):
        weights = {}
        selected = [(meta, windows) for meta, windows, _ in events if meta["kind"] == kind]
        for _, windows in selected:
            for stamp in london_start(windows[0]):
                day = "weekend_holiday" if stamp.dayofweek >= 5 or stamp.normalize() in HOLIDAYS else "weekday"
                key = (day, stamp.hour)
                weights[key] = weights.get(key, 0) + .5 / len(selected)
        result.append(sum(
            w * frame[f"profile_{day}_daily_mean_kwh"] * frame[f"profile_{day}_hour_{hour:02d}_mean_share"]
            for (day, hour), w in weights.items()
        ))
    return np.column_stack(result)


def learn(x, y, d, query, propensity, causal_forest=False, *, x_only=False):
    if not x_only:
        pseudo = np.empty_like(y)
    imputed = np.empty_like(y)
    if causal_forest:
        from econml.grf import CausalForest

        y_residual = np.empty_like(y)
        d_residual = np.empty(len(d))
    folds = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED)
    for train, valid in folds.split(x, d):
        fit = nuisance(x.iloc[train], y[train], d[train], x.iloc[valid])
        if not x_only:
            pseudo[valid] = dr_scores(y[valid], d[valid], fit)
        m0, m1, ps = fit
        if causal_forest:
            y_residual[valid] = y[valid] - (1 - ps[:, None]) * m0 - ps[:, None] * m1
            d_residual[valid] = d[valid].astype(float) - ps
        imputed[valid] = np.where(d[valid, None], y[valid] - m0, m1 - y[valid])
    transform = prepare(x)
    training, test = transform.fit_transform(x), transform.transform(query)
    x_predict, dr_predict = [], []
    for j in range(y.shape[1]):
        t0, t1 = (XGBRegressor(**BOOST).fit(training[group], imputed[group, j]).predict(test)
                  for group in (~d, d))
        x_predict.append(propensity * t0 + (1 - propensity) * t1)
        if not x_only:
            dr_predict.append(XGBRegressor(**BOOST).fit(training, pseudo[:, j]).predict(test))
    predictions = {"x_learner": np.column_stack(x_predict)}
    if not x_only:
        predictions["dr_learner"] = np.column_stack(dr_predict)
    if causal_forest:
        forest_predictions = []
        for residual in y_residual.T:
            forest = CausalForest(**FOREST).fit(training, d_residual, residual)
            forest_predictions.append(forest.predict(test).ravel())
        predictions["causal_forest"] = np.column_stack(forest_predictions)
    return predictions


def cross_fit(x, y, d, baseline, causal_forest=False):
    scores = np.full_like(y, np.nan)
    m0, m1 = np.full_like(y, np.nan), np.full_like(y, np.nan)
    e = np.full(len(y), np.nan)
    model_names = (*NAMES[:2], "causal_forest") if causal_forest else NAMES[:2]
    predictions = {name: np.full_like(y, np.nan) for name in model_names}
    ranks = {name: np.full_like(y, np.nan) for name in (*model_names, NAMES[-1])}
    rng = np.random.default_rng(SEED)
    tie_break = rng.permutation(len(y))
    folds = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(x, d):
        fit = nuisance(x.iloc[train], y[train], d[train], x.iloc[test])
        m0[test], m1[test], e[test] = fit
        scores[test] = dr_scores(y[test], d[test], fit)
        fold_predictions = learn(x.iloc[train], y[train], d[train], x.iloc[test], fit[2], causal_forest)
        for name, prediction in fold_predictions.items():
            predictions[name][test] = prediction
        load = np.where(np.isfinite(baseline[test]), baseline[test], np.nanmedian(baseline[train], axis=0))
        benefit_predictions = {name: pred * DIRECTION for name, pred in fold_predictions.items()}
        benefit_predictions[NAMES[-1]] = load
        for name, pred in benefit_predictions.items():
            ordered = np.lexsort((np.broadcast_to(tie_break[test, None], pred.shape), pred), axis=0)
            rank = np.argsort(ordered, axis=0)
            ranks[name][test] = (rank + .5) / len(test)
    if not all(np.isfinite(arr).all() for arr in (scores, *ranks.values(), *predictions.values())):
        raise ValueError("Missing out-of-fold predictions")
    return scores, ranks, predictions, tie_break, (m0, m1, e)


def validation(score, ranks, predictions, d, tie_break, *, outcome_names=OUTCOMES, direction=DIRECTION, paired_models=()):
    n = len(score)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS).astype(np.int16)
    counts = np.rint(n * GRID).astype(int)
    out = {}
    for j, key in enumerate(outcome_names):
        benefit = score[:, j] * direction[j]
        mean, boot_mean = benefit.mean(), weights @ benefit / n
        result, paired = {}, {}
        for name in ranks:
            order = np.lexsort((tie_break, -ranks[name][:, j]))
            quarters = np.array_split(order, 4)
            rows, quarter_draws = [], []
            for group in quarters:
                sampled = weights[:, group]
                group_draws = (sampled @ benefit[group]) / sampled.sum(axis=1)
                quarter_draws.append(group_draws)
                rows.append({
                    "households": len(group), "dynamic": int(d[group].sum()),
                    "benefit_kwh": interval(benefit[group].mean(), group_draws),
                    "predicted_benefit_kwh": (float(predictions[name][group, j].mean() * direction[j])
                                              if name in predictions else None),
                })
            curve, boot_curve = np.zeros(len(GRID)), np.zeros((BOOTSTRAPS, len(GRID)))
            for k, count in enumerate(counts[1:-1], start=1):
                group = order[:count]
                sampled = weights[:, group]
                sampled_mean = (sampled @ benefit[group]) / sampled.sum(axis=1)
                curve[k] = (count / n) * (benefit[group].mean() - mean)
                boot_curve[:, k] = (count / n) * (sampled_mean - boot_mean)
            a, boot_a = trapezoid(curve, GRID), trapezoid(boot_curve, GRID, axis=1)
            top = rows[0]["benefit_kwh"]["estimate"]
            bottom = rows[-1]["benefit_kwh"]["estimate"]
            paired[name] = (top - mean, quarter_draws[0] - boot_mean, a, boot_a)
            result[name] = {
                "quartiles_strongest_to_weakest": rows,
                "top_minus_bottom": interval(top - bottom, quarter_draws[0] - quarter_draws[-1]),
                "top_minus_random": interval(top - mean, quarter_draws[0] - boot_mean),
                "qini": {"fractions": GRID.tolist(), "gain": [interval(p, b) for p, b in zip(curve, boot_curve.T, strict=True)],
                         "area": interval(a, boot_a)},
            }
        comparison = {}
        if NAMES[-1] in paired:
            b, bb, b_area, b_area_draw = paired[NAMES[-1]]
            for name in predictions:
                t, bt, a, ba = paired[name]
                comparison[name] = {"top_quarter_gain": interval(t - b, bt - bb),
                                    "qini_area_gain": interval(a - b_area, ba - b_area_draw)}
        out[key] = {"average_benefit": interval(mean, boot_mean), "rankings": result,
                    "paired_vs_historical_window_load": comparison}
        if "causal_forest" in paired:
            t, bt, a, ba = paired["causal_forest"]
            out[key]["paired_forest_minus_learner"] = {}
            for name in (name for name in NAMES[:2] if name in paired):
                b, bb, b_area, b_area_draw = paired[name]
                out[key]["paired_forest_minus_learner"][name] = {
                    "top_quarter_gain": interval(t - b, bt - bb),
                    "qini_area_gain": interval(a - b_area, ba - b_area_draw),
                }
        if paired_models:
            comparisons = {}
            for model, baseline in paired_models:
                t, bt, a, ba = paired[model]
                b, bb, b_area, b_area_draw = paired[baseline]
                comparisons[f"{model}_minus_{baseline}"] = {
                    "top_quarter_gain": interval(t - b, bt - bb),
                    "qini_area_gain": interval(a - b_area, ba - b_area_draw),
                }
            out[key]["paired_model_comparisons"] = comparisons
    return out


def check_overlap(x, y, d, scores, ranks, predictions, tie_break, fitted):
    _, _, e = fitted
    # Median imputation and indicators are for describing covariate balance only.
    numeric = x.fillna(x.median()).fillna(0).to_numpy()
    missing = x.columns[x.isna().any()]
    full_x = np.column_stack((numeric, x[missing].isna().to_numpy(dtype=float)))
    scores_by_floor = {}
    for floor in (.01, PROPENSITY_FLOOR, .05, .10):
        base, correction, _, _ = estimating_terms(y, d, *fitted, floor)
        scores_by_floor[str(floor)] = base + correction
    np.testing.assert_allclose(scores_by_floor[str(PROPENSITY_FLOOR)], scores, atol=1e-10)
    outcomes = {}
    for j, name in enumerate(OUTCOMES):
        benefit = scores[:, j] * DIRECTION[j]
        outcomes[name] = {}
        for model in NAMES[:2]:
            ordered = np.lexsort((tie_break, -ranks[model][:, j]))
            quarters = np.array_split(ordered, 4)
            rows = []
            for group in quarters:
                arms = d[group]
                p = e[group]
                arm_counts = {"dynamic": int(arms.sum()), "flat": int((~arms).sum())}
                diagnostic = propensity_diagnostics(p, arms)["overlap"]
                clipped = np.clip(p, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
                weights = np.where(arms, 1 / clipped, 1 / (1 - clipped))
                s = benefit[group]
                top_n = max(1, round(.01 * len(s)))
                absolute = np.abs(s)
                rows.append({
                    "households": arm_counts,
                    "overlap": diagnostic,
                    "weight_p95_max": [float(np.percentile(weights, 95)), float(weights.max())],
                    "balance_unweighted": balance_summary(full_x[group], arms, np.full(len(group), .5)),
                    "balance_weighted": balance_summary(full_x[group], arms, p),
                    "mean_predicted_benefit": float(np.mean(predictions[model][group, j]) * DIRECTION[j]),
                    "mean_adjusted_benefit": float(s.mean()),
                    "sd_aipw_scores": float(s.std(ddof=1)),
                    "share_absolute_score_from_top_1pct": float(np.sort(absolute)[-top_n:].sum() / absolute.sum()),
                })
            top, bottom = quarters[0], quarters[-1]
            outcomes[name][model] = {
                "quartiles_strongest_to_weakest": rows,
                "top_minus_bottom_by_weight_floor": {
                    floor: float((terms[top, j].mean() - terms[bottom, j].mean()) * DIRECTION[j])
                    for floor, terms in scores_by_floor.items()
                },
            }
    return {"propensity": propensity_diagnostics(e, d),
            "propensity_min_max": [float(e.min()), float(e.max())],
            "propensity_floor": PROPENSITY_FLOOR, "balance_encoded_columns": full_x.shape[1],
            "outcomes": outcomes}


def evaluate(project, overlap=False, causal_forest=False):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())["full_sample"]
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The events differ from the main analysis")

    readings = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(readings, events))
    d = frame.index.str.startswith("D")
    counts = {"dynamic": int(d.sum()), "flat": int((~d).sum())}
    if counts != reference["households"] or history != reference["features"]["history"]:
        raise ValueError("Unexpected household or feature coverage")
    x = frame[history]
    y = frame[list(OUTCOMES)].to_numpy()
    score, ranks, predictions, tie_break, fitted = cross_fit(x, y, d, historical_load(frame, events), causal_forest)
    if overlap:
        previous = json.loads((project / "output/eda/sb-uplift-learners.json").read_text())
        checks = check_overlap(x, y, d, score, ranks, predictions, tie_break, fitted)
        for outcome, models in checks["outcomes"].items():
            for model, result in models.items():
                original = previous["results"][outcome]["rankings"][model]["quartiles_strongest_to_weakest"]
                np.testing.assert_allclose([r["mean_adjusted_benefit"] for r in result["quartiles_strongest_to_weakest"]],
                                           [r["benefit_kwh"]["estimate"] for r in original], atol=1e-10)
        return {"households": counts, "outer_folds": OUTER_FOLDS, **checks}
    return {"households": counts, "features": history, "outer_folds": OUTER_FOLDS, "inner_folds": INNER_FOLDS,
            **({"forest": FOREST} if causal_forest else {}),
            "bootstrap_draws": BOOTSTRAPS, "seed": SEED, "model": BOOST,
            "target": "Average kWh response per event in the observed calendar, oriented as reduction for SB high and increase for SB low",
            "interval_method": "Paired household bootstrap with fixed out-of-fold rankings and AIPW scores; pointwise, conditional on the calendar",
            "results": validation(score, ranks, predictions, d, tie_break)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--causal-forest", action="store_true", help="Include an honest residualized EconML causal forest")
    mode.add_argument("--overlap", action="store_true", help="Report diagnostics for the saved rankings")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project, overlap=args.overlap, causal_forest=args.causal_forest), indent=2, allow_nan=False))
