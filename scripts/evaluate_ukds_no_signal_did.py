"""Estimate tariff effects on complete days without scheduled price signals."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, interval
from evaluate_ukds_load_did import london_start, trial_day
from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_system_peaks import HOLIDAYS
from evaluate_ukds_tariff_did import N_FOLDS, SEED, build_panel, dr_att, fit_nuisances
from plot_ukds_matched_price_windows import iter_readings
from plot_ukds_tariff_signals import BASE, read_calendar

SHIFT = pd.Timedelta(days=364)
NAMES = ("daily_kwh", "evening_kwh", "other_hours_kwh")
CLOCK = (np.arange(48) + 10) % 48
PEAK = (CLOCK >= 33) & (CLOCK < 39)


def meter_days(project, panel):
    readings_by_year, days = {}, {}
    for group, period, homes, dates, readings in iter_readings(project, panel):
        local = london_start(dates)
        local_days = trial_day(local)
        counts = local_days.value_counts()
        keep = local_days.isin(counts.index[counts == 48])
        kept_days = local_days[keep].unique()
        slots = local[keep].hour * 2 + local[keep].minute // 30
        np.testing.assert_array_equal(slots.to_numpy(), np.tile(CLOCK, len(kept_days)))
        if period in days:
            assert kept_days.equals(days[period])
        days[period] = kept_days
        readings_by_year[group, period] = readings[keep].reshape(-1, 48, len(homes)).transpose(2, 0, 1)
    return readings_by_year, days


def calendars(project, days):
    schedule = read_calendar(project)
    signal_days = schedule.loc[schedule["Price"].ne(BASE), "day"].unique()
    paired = days["post"].intersection(days["pre"] + SHIFT)
    paired = paired[~paired.isin(HOLIDAYS) & ~(paired - SHIFT).isin(HOLIDAYS)]
    result = {"all_matched_days": paired}
    for keep_away in (0, 1, 2):
        excluded = set()
        for shift in range(-keep_away, keep_away + 1):
            excluded.update(pd.DatetimeIndex(signal_days) + pd.Timedelta(days=shift))
        result[f"buffer_{keep_away}_days"] = paired[~paired.isin(excluded)]
    return result


def summarize(energy, date_positions):
    mean_profile = energy[:, date_positions].mean(axis=1)
    total = mean_profile.sum(axis=1)
    peak = mean_profile[:, PEAK].sum(axis=1)
    return np.column_stack((total, peak, total - peak, mean_profile))


def evaluate_group(before, after, d, x, history, folds):
    change = after - before
    e, trend = fit_nuisances(x, history, d, change[:, :len(NAMES)], folds)
    assert np.all((e > 0) & (e < 1))
    residual = change[:, :len(NAMES)] - trend
    weights = e[~d] / (1 - e[~d])
    assert np.isfinite(weights).all()

    def effect(tr, co):
        before_tr, after_tr = before[d][tr].mean(axis=0), after[d][tr].mean(axis=0)
        before_co, after_co = before[~d][co].mean(axis=0), after[~d][co].mean(axis=0)
        unadjusted = (after_tr - before_tr) - (after_co - before_co)
        pooled_shares = np.stack((after_tr, before_tr, after_co, before_co))[:, :2]
        share_change = 100 * (pooled_shares[:, 1] / pooled_shares[:, 0]) @ np.array([1, -1, -1, 1])
        adjusted = residual[d][tr].mean(axis=0) - np.average(residual[~d][co], weights=weights[co], axis=0)
        baseline = after_tr[0] - np.array([unadjusted[0], adjusted[0]])
        percent = 100 * np.array([unadjusted[0], adjusted[0]]) / baseline
        return unadjusted, adjusted, percent, share_change

    tr, co = np.flatnonzero(d), np.flatnonzero(~d)
    point = effect(np.arange(len(tr)), np.arange(len(co)))
    rng = np.random.default_rng(SEED)
    draws = [effect(rng.integers(len(tr), size=len(tr)), rng.integers(len(co), size=len(co)))
             for _ in range(BOOTSTRAPS)]
    raw, dr, percent, share = [np.stack(values) for values in zip(*draws, strict=True)]
    adjusted = dr_att(d, change[:, 0], e, trend[:, 0])
    np.testing.assert_allclose(point[1][0], adjusted["att"])
    np.testing.assert_allclose(point[0][0], point[0][len(NAMES):].sum())
    return {
        "group_daily_means_pre_post": {
            name: [float(period[group, 0].mean()) for period in (before, after)]
            for name, group in (("dynamic", d), ("flat", ~d))},
        "did": dict(zip(NAMES, [interval(v, draws) for v, draws in zip(point[0], raw.T)])),
        "dr_did": dict(zip(NAMES, [interval(v, draws) for v, draws in zip(point[1], dr.T)])),
        "percent_of_treated_counterfactual": {
            key: interval(v, draws) for key, v, draws in zip(("did", "dr_did"), point[2], percent.T)},
        "half_hour_did": [interval(v, draws) for v, draws in zip(point[0][len(NAMES):], raw.T[len(NAMES):])],
        "pooled_evening_share_did_pp": interval(point[3], share),
        "control_effective_households": adjusted["overlap"]["control_effective_households"],
        "treated_outside_control_score_range": adjusted["overlap"]["dynamic_outside_control_score_range"],
    }


def raw_daily_check(delta, d):
    terms = [delta[mask] for mask in (d, ~d)]
    rng = np.random.default_rng(SEED)
    samples = [part[rng.integers(len(part), size=(BOOTSTRAPS, len(part)))].mean(axis=1) for part in terms]
    return interval(terms[0].mean() - terms[1].mean(), samples[0] - samples[1])


def run(project):
    panel, _ = build_panel(project)
    grids, days = meter_days(project, panel)
    # Grid rows follow the same tariff-group order in both years.
    ids = pd.Index([*panel.index[panel["group"].eq("N")], *panel.index[panel["group"].eq("D")]])
    d = panel.loc[ids, "group"].eq("D").to_numpy()
    np.testing.assert_array_equal((d.sum(), (~d).sum()), (599, 2184))
    x, full_history, _, _, _, _ = household_features(project, pd.DataFrame(index=ids))
    assert x.index.equals(ids) and len(full_history) == 206
    weekly = x.columns[x.columns.str.endswith(("_weekly_sd_share", "_mean_adjacent_week_shift"))].tolist()
    history = select_variants(x.filter(regex=r"^profile_"))["volume_and_shape"] + weekly + [
        "mean_within_week_weekend_weekday_gap"]
    assert set(history).issubset(x.columns)
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(x, d))
    before = np.concatenate([grids[group, "pre"] for group in ("N", "D")])
    after = np.concatenate([grids[group, "post"] for group in ("N", "D")])
    paired = calendars(project, days)
    results = {}
    diagnostics = {}
    for name, post in paired.items():
        pre = post - SHIFT
        p0, p1 = days["pre"].get_indexer(pre), days["post"].get_indexer(post)
        assert np.all(p0 >= 0) and np.all(p1 >= 0) and pre.dayofweek.equals(post.dayofweek)
        before_stats, after_stats = summarize(before, p0), summarize(after, p1)
        results[name] = evaluate_group(before_stats, after_stats, d, x, history, folds)
        results[name]["day_pairs"] = len(post)
        results[name]["post_dates"] = post.strftime("%Y-%m-%d").tolist()
        if name == "buffer_1_days":
            p0_totals = before[:, p0].sum(axis=2)
            p1_totals = after[:, p1].sum(axis=2)
            e_full, trends_full = fit_nuisances(x, full_history, d, (after_stats - before_stats)[:, :1], folds)
            full_unclipped = dr_att(d, (after_stats - before_stats)[:, 0], e_full, trends_full[:, 0])
            full_clipped = dr_att(d, (after_stats - before_stats)[:, 0], np.clip(e_full, .03, .97), trends_full[:, 0])
            diagnostics["full_history_propensity"] = {
                "features": len(full_history), "odds_unclipped": full_unclipped, "odds_clipped_03_97": full_clipped}
            early = post.month < 10
            diagnostics["pre_only_july_sep_vs_oct_dec"] = raw_daily_check(
                p0_totals[:, ~early].mean(axis=1) - p0_totals[:, early].mean(axis=1), d)
            diagnostics["leave_one_month_out"] = {
                f"2013-{month:02}": raw_daily_check((p1_totals - p0_totals)[:, post.month != month].mean(axis=1), d)
                for month in sorted(set(post.month))}
        print(f"{name}: {len(post)} paired dates", flush=True)
    return {
        "households": {"dynamic": int(d.sum()), "flat": int((~d).sum())}, "calendar": "July–December, 2012 and 2013.",
        "day_definition": "05:00 to 05:00 London time. Only 48-slot trial days; official bank holidays excluded in both years.",
        "date_matching": "2013 date minus 364 days; same weekday and local hours.",
        "primary": "buffer_1_days: omit days of any tariff signal and the trial day on either side.",
        "estimand": "ATT on electricity use over complete no-signal days, conditional on the parallel-trends assumption.",
        "bootstrap_draws": BOOTSTRAPS, "interval_method": "Tariff-stratified household bootstrap conditional on dates and nuisance fits.",
        "adjustment": "Five-fold cross-fitted logistic propensity and ridge control trends on the handcrafted profile "
                      "used in the earlier load DiD.",
        "adjustment_features": history,
        "profile_clock": [f"{clock // 2:02}:{clock % 2 * 30:02}" for clock in CLOCK],
        "results": results, "diagnostics": diagnostics,
    }


def plot(result, path):
    primary = result["results"]["buffer_1_days"]
    data = primary["half_hour_did"]
    x = np.arange(48) / 2 + .25
    estimate = np.array([v["estimate"] for v in data])
    lower, upper = np.asarray([v["ci95"] for v in data]).T
    fig, ax = plt.subplots(figsize=(9.0, 3.9), facecolor="#f0f3f7")
    fig.subplots_adjust(left=.115, right=.97, top=.73, bottom=.23)
    ax.set_facecolor("#fcfdff")
    ax.axhline(0, color="#778596", lw=1)
    ax.axvspan(11.5, 14.5, color="#e7b5c5", alpha=.30, lw=0)
    ax.fill_between(x, lower, upper, color="#a9b5c2", alpha=.38, lw=0)
    ax.plot(x, estimate, color="#8d3759", lw=2)
    ax.set_xlim(0, 24)
    ax.set_xticks(np.arange(0, 25, 4), [f"{(5 + hour) % 24:02}:00" for hour in range(0, 25, 4)])
    ax.set_ylabel("DiD (kWh per household\nper half-hour)")
    ax.set_xlabel("London local time")
    ax.grid(axis="y", color="#dce4ec", linewidth=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.115, .91, "Electricity use on days without price signals", fontsize=16, weight="bold", color="#202c3b")
    fig.text(.115, .81, f"{primary['day_pairs']} matched days · At least two days from any price signal",
             fontsize=10, color="#536172")
    fig.text(.115, .055, "Grey shows pointwise 95% household intervals. Pink marks the regular evening peak.",
             fontsize=8.5, color="#536172")
    fig.savefig(path, dpi=210)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.project)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(result, args.output.with_suffix(".png"))
