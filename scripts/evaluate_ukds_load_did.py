"""Estimate the effect of dynamic tariff participation in matched price windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from build_ukds_daily_features import HALF_HOUR, TIME_ZONE
from evaluate_ukds_cost_forecast import CATEGORICAL_SURVEY, NUMERIC_SURVEY
from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_tariff_did import N_FOLDS, SEED, build_panel, dr_att, fit_nuisances
from plot_ukds_matched_price_windows import iter_readings, windows

BOOTSTRAPS = 4000
OUTCOMES = ("high", "low", "other_on_event_days", "total_on_event_days")


def london_start(end):
    return (pd.DatetimeIndex(end) - HALF_HOUR).tz_localize("UTC").tz_convert(TIME_ZONE).tz_localize(None)


def trial_day(start):
    return (start - pd.Timedelta(hours=5)).normalize()


def match_variants(project):
    main, dropped = windows(project)
    early, _ = windows(project, offset_days=371)
    late, _ = windows(project, offset_days=357)
    common = pd.Index(main["post"]).intersection(early["post"]).intersection(late["post"])
    if dropped or not len(common):
        raise ValueError("Unexpected coverage for calendar matching")
    specs = {"main": main}
    for name, grid in (("reference", main), ("one_week_earlier", early), ("one_week_later", late)):
        specs[name] = grid.set_index("post").loc[common].reset_index(names="post")
    return specs


def selected_totals(grid, period, dates, readings):
    indexer = dates.get_indexer(grid[period])
    if (indexer < 0).any() or not np.isfinite(readings[indexer]).all():
        raise ValueError("Missing selected readings in complete panel")
    high = grid["high"].to_numpy()
    return readings[indexer[high]].sum(axis=0), readings[indexer[~high]].sum(axis=0)


def build_outcomes(project, panel, calendars):
    results = {}
    local_days = trial_day(london_start(calendars["main"]["post"]))
    event_days = local_days.unique()
    if event_days.min() < pd.Timestamp("2013-07-01") or event_days.max() >= pd.Timestamp("2013-12-31"):
        raise ValueError("Need complete local event days inside the balanced UTC panel")
    day_slot_counts = {}
    for group, period, homes, dates, readings in iter_readings(project, panel):
        frame = pd.DataFrame(index=homes)
        for label, calendar in calendars.items():
            frame[f"{label}_high"], frame[f"{label}_low"] = selected_totals(calendar, period, dates, readings)
        local = london_start(dates)
        days = trial_day(local)
        expected_days = event_days - pd.Timedelta(days=364) if period == "pre" else event_days
        in_event_days = days.isin(expected_days)
        slot_counts = pd.Series(days[in_event_days]).value_counts()
        if len(slot_counts) != len(event_days) or not slot_counts.isin([46, 48, 50]).all():
            raise ValueError("Incomplete event days")
        day_slot_counts[period] = int(in_event_days.sum())
        frame["main_total_on_event_days"] = readings[in_event_days].sum(axis=0)
        frame["main_other_on_event_days"] = (
            frame["main_total_on_event_days"] - frame["main_high"] - frame["main_low"]
        )
        if period == "pre":
            evening = (local.hour >= 17) & (local.hour < 20)
            for month in range(7, 13):
                frame[f"evening_{month:02}"] = readings[evening & (local.month == month)].sum(axis=0) / (
                    evening & (local.month == month)
                ).sum() * 6
        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError("Missing readings in outcome or placebo window")
        results[group, period] = frame

    if day_slot_counts["pre"] != day_slot_counts["post"]:
        raise ValueError("Different event-day durations in the two periods")
    return {period: pd.concat([results[group, period] for group in ("N", "D")]).loc[panel.index]
            for period in ("pre", "post")}, len(event_days), day_slot_counts["post"]


def did(pre, post, treated):
    delta = post - pre
    return delta[treated].mean(axis=0) - delta[~treated].mean(axis=0)


def share_did(pre, post, treated):
    def share(values):
        return 100 * values[..., 0] / values[..., :2].sum(axis=-1)

    pre_d, pre_n = pre[treated].mean(axis=0), pre[~treated].mean(axis=0)
    post_d, post_n = post[treated].mean(axis=0), post[~treated].mean(axis=0)
    return (share(post_d) - share(pre_d)) - (share(post_n) - share(pre_n))


def simple_did(pre, post, treated):
    before, during = (frame[[f"main_{outcome}" for outcome in OUTCOMES]].to_numpy() for frame in (pre, post))
    point = np.r_[did(before, during, treated), share_did(before, during, treated)]
    rows = [np.flatnonzero(mask) for mask in (treated, ~treated)]
    bootstrap_groups = treated[np.concatenate(rows)]
    rng = np.random.default_rng(SEED)
    values = np.empty((BOOTSTRAPS, len(point)))
    for i in range(BOOTSTRAPS):
        draw = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in rows])
        # Each draw preserves the paired pre/post readings for a household.
        values[i] = np.r_[did(before[draw], during[draw], bootstrap_groups),
                          share_did(before[draw], during[draw], bootstrap_groups)]
    intervals = np.quantile(values, [0.025, 0.975], axis=0).T
    return {
        label: {"estimate": float(value), "ci95": bounds.tolist(),
                "unit": "percentage points" if label == "pooled_high_share" else "kWh per household"}
        for label, value, bounds in zip((*OUTCOMES, "pooled_high_share"), point, intervals)
    }


def balance(panel, columns, treated, propensity):
    encoded = pd.get_dummies(panel[columns], columns=[col for col in columns if col in CATEGORICAL_SURVEY], dummy_na=True)
    numeric = [col for col in columns if col not in CATEGORICAL_SURVEY]
    encoded = pd.concat([encoded, encoded[numeric].isna().add_suffix("_missing")], axis=1)
    x = encoded.fillna(encoded.median()).to_numpy(dtype=float)
    scale = np.sqrt((x[treated].var(axis=0) + x[~treated].var(axis=0)) / 2)
    active = np.isfinite(scale) & (scale > 0)
    x, scale = x[:, active], scale[active]
    odds = propensity[~treated] / (1 - propensity[~treated])
    means = x[treated].mean(axis=0)
    before = abs(means - x[~treated].mean(axis=0)) / scale
    after = abs(means - np.average(x[~treated], axis=0, weights=odds)) / scale
    return {
        "encoded_features": int(active.sum()),
        "median_abs_smd": {"before": float(np.median(before)), "after": float(np.median(after))},
        "max_abs_smd": {"before": float(before.max()), "after": float(after.max())},
        "above_0_1": {"before": int((before > 0.1).sum()), "after": int((after > 0.1).sum())},
    }


def adjusted(panel, pre, post, treated):
    variants = select_variants(panel.filter(regex=r"^profile_"))
    weekly = panel.columns[panel.columns.str.endswith(("_weekly_sd_share", "_mean_adjacent_week_shift"))].tolist()
    history = variants["volume_and_shape"] + weekly + ["mean_within_week_weekend_weekday_gap"]
    survey = list(CATEGORICAL_SURVEY + NUMERIC_SURVEY)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(panel, treated))
    results = {}
    for name, columns in (("volume", variants["volume"]), ("history", history),
                          ("survey_only", survey), ("history_plus_survey", history + survey)):
        row = {"features": columns, "outcomes": {}}
        labels = [f"main_{outcome}" for outcome in OUTCOMES]
        changes = (post[labels] - pre[labels]).to_numpy()
        propensity, trends = fit_nuisances(panel, columns, treated, changes, folds)
        for outcome, delta, trend in zip(OUTCOMES, changes.T, trends.T):
            att = dr_att(treated, delta, propensity, trend)
            result = row["outcomes"][outcome] = {
                "estimate": att["att"],
                "ci95": [att["att"] - 1.96 * att["se"], att["att"] + 1.96 * att["se"]],
                "outcome_regression_att": att["outcome_regression_att"],
            }
            errors = np.concatenate([delta[test[~treated[test]]] - delta[train[~treated[train]]].mean()
                                     for train, test in folds])
            result["control_trend_rmse"] = float(np.sqrt(np.mean((delta[~treated] - trend[~treated])**2)))
            result["baseline_trend_rmse"] = float(np.sqrt(np.mean(errors**2)))
        row["overlap"] = att["overlap"]
        row["propensity_roc_auc"] = float(roc_auc_score(treated, propensity))
        row["balance"] = balance(panel, columns, treated, propensity)
        results[name] = row
    return results


def pretrends(pre, treated):
    results = {}
    for month in range(7, 13):
        values = pre[f"evening_{month:02}"].to_numpy()
        delta = values - pre["evening_07"].to_numpy()
        gap_change = delta[treated].mean() - delta[~treated].mean()
        se = np.sqrt(sum(delta[mask].var(ddof=1) / mask.sum() for mask in (treated, ~treated)))
        results[f"2012-{month:02}"] = {
            "gap": float(values[treated].mean() - values[~treated].mean()),
            "change_since_july": float(gap_change),
            "ci95": [float(gap_change - 1.96 * se), float(gap_change + 1.96 * se)],
        }
    return results


def evaluate(project):
    panel, _ = build_panel(project)
    weekly = pd.read_parquet(project / "data/processed/ukds-7857/baseline_weekly_flexibility.parquet")
    panel = panel.join(weekly, validate="one_to_one")
    calendars = match_variants(project)
    outcomes, days, day_slots = build_outcomes(project, panel, calendars)
    pre, post = outcomes["pre"], outcomes["post"]
    treated = panel["group"].eq("D").to_numpy()
    survey = panel[list(CATEGORICAL_SURVEY + NUMERIC_SURVEY)].notna().any(axis=1).to_numpy()
    return {
        "households": {"dynamic": int(treated.sum()), "control": int((~treated).sum())},
        "any_survey_feature": {"dynamic": int(survey[treated].sum()), "control": int(survey[~treated].sum())},
        "event_days": days,
        "event_day_slots": day_slots,
        "bootstrap_draws": BOOTSTRAPS,
        "folds": N_FOLDS,
        "seed": SEED,
        "simple_did": simple_did(pre, post, treated),
        "dr_did_kwh": adjusted(panel, pre, post, treated),
        "calendar_sensitivity_kwh": {
            name: {
                "slots": {"high": int(grid["high"].sum()), "low": int((~grid["high"]).sum())},
                **dict(zip(("high", "low"), did(pre[[f"{name}_high", f"{name}_low"]].to_numpy(),
                                               post[[f"{name}_high", f"{name}_low"]].to_numpy(),
                                               treated).tolist())),
            }
            for name, grid in calendars.items()
        },
        "evening_pretrends_kwh_per_household_day": pretrends(pre, treated),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
