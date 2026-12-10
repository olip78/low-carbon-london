"""Align the matched-window contrast and DiD on identical quiet dates and households."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, SEED, START, interval
from evaluate_ukds_event_tlearner import match, read_calendar
from evaluate_ukds_load_did import london_start, trial_day
from evaluate_ukds_no_signal_did import SHIFT, calendars, meter_days
from evaluate_ukds_tariff_did import N_FOLDS, build_panel, fit_nuisances

KINDS = ("sb_high", "sb_low", "cm")
METRICS = ("event_att", "event_to_reference_att", "reference_att_2013", "reference_did")


def energy_at(grid, days, stamps, *, pre=False):
    local = london_start(stamps)
    dates = trial_day(local)
    if pre:
        dates = dates - SHIFT
    date_positions = days.get_indexer(dates)
    assert (date_positions >= 0).all()
    slot_positions = (local.hour * 2 + local.minute // 30 - 10) % 48
    return grid[:, date_positions, slot_positions].sum(axis=1)


def inputs(readings, days, events):
    event_points = {kind: [] for kind in KINDS}
    event_list = {kind: [] for kind in KINDS}
    pre = np.concatenate([readings[g, "pre"] for g in ("N", "D")])
    post = np.concatenate([readings[g, "post"] for g in ("N", "D")])
    possible = set(days["post"])

    for meta, windows, references in events:
        central = windows[0]
        if not set(trial_day(london_start(central))).issubset(possible) or pd.Timestamp(meta["day"]).month < 7:
            continue
        r_post = np.mean([energy_at(post, days["post"], ref[0]) for ref in references], axis=0)
        r_pre = np.mean([energy_at(pre, days["pre"], ref[0], pre=True) for ref in references], axis=0)
        fact = energy_at(post, days["post"], central)
        event_points[meta["kind"]].append(np.column_stack((fact, fact - r_post, r_post, r_post - r_pre)))
        event_list[meta["kind"]].append(meta)
    assert all(event_points.values())
    data = np.column_stack([np.mean(event_points[kind], axis=0) for kind in KINDS])
    return data, event_list


def summary(data, d, e, fitted):
    residual = data - fitted
    odds = e[~d] / (1 - e[~d])
    assert np.isfinite(odds).all()
    raw_t, raw_c = data[d], data[~d]
    fit_t, fit_c = residual[d], residual[~d]

    def values(t, c):
        raw = raw_t[t].mean(axis=0) - raw_c[c].mean(axis=0)
        att = fit_t[t].mean(axis=0) - np.average(fit_c[c], weights=odds[c], axis=0)
        return np.stack((raw.reshape(len(KINDS), -1), att.reshape(len(KINDS), -1)))

    point = values(np.arange(len(raw_t)), np.arange(len(raw_c)))
    rng = np.random.default_rng(SEED)
    draws = np.stack([values(rng.integers(len(raw_t), size=len(raw_t)), rng.integers(len(raw_c), size=len(raw_c)))
                      for _ in range(BOOTSTRAPS)])
    np.testing.assert_allclose(draws[..., 0] - draws[..., 1], draws[..., 2], atol=1e-10)
    return {
        name: {kind: {key: interval(point[i, j, k], draws[:, i, j, k]) for k, key in enumerate(METRICS)}
               for j, kind in enumerate(KINDS)}
        for i, name in enumerate(("unadjusted", "adjusted"))
    }


def run(project):
    panel, _ = build_panel(project)
    readings, days = meter_days(project, panel)
    quiet = set(calendars(project, days)["buffer_1_days"])
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    schedule = read_calendar(project)
    primary, excluded = match(schedule, dates, eligible_reference_days=quiet)
    original, old_excluded = match(schedule, dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in original] == prior["used_events"] and old_excluded == prior["excluded_events"]
    data, events = inputs(readings, days, primary)
    for subset in events.values():
        assert all(pd.Timestamp(day) in quiet for e in subset for day in e["reference_days"])

    ids = pd.Index([*panel.index[panel["group"].eq("N")], *panel.index[panel["group"].eq("D")]])
    d = panel.loc[ids, "group"].eq("D").to_numpy()
    np.testing.assert_array_equal((d.sum(), (~d).sum()), (599, 2184))
    x, _, _, _, _, _ = household_features(project, pd.DataFrame(index=ids))
    assert x.index.equals(ids)
    history = json.loads((project / "output/eda/no-signal-did.json").read_text())["adjustment_features"]
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(x, d))
    e, fitted = fit_nuisances(x, history, d, data, folds)
    assert np.all((e > 0) & (e < 1))
    return {
        "definition": "July–December events and strict no-signal reference windows. Both approaches use the same event-weighted references and treated population.",
        "reference_calendar": "No signal during the reference day, preceding day or following day. Corresponding 2012 local windows are 364 days earlier.",
        "households": {"dynamic": int(d.sum()), "flat": int((~d).sum())},
        "eligible_2013_reference_days": len(quiet), "events": events,
        "used_2013_reference_anchors": {k: len({date for e in subset for date in e["reference_days"]})
                                        for k, subset in events.items()},
        "dropped_second_half_events": [e for e in excluded if pd.Timestamp(e["day"]).month >= 7],
        "units": "kWh per dynamic-tariff household per event-length window.",
        "bootstrap_draws": BOOTSTRAPS,
        "adjustment": "Common cross-fitted logistic propensity weights and ridge control outcomes from the no-signal days DiD.",
        "results": summary(data, d, e, fitted),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.project), indent=2, allow_nan=False) + "\n")
