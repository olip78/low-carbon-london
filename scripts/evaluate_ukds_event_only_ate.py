"""Estimate tariff ATE and ATT using observed consumption in scheduled event windows."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_aggregate_peak_load import impact
from evaluate_ukds_ate_report import boosted_nuisance
from evaluate_ukds_att_sensitivity import att_check
from evaluate_ukds_cnn16_ate import CM_WINDOWS, estimates, fit_models, population, plot
from evaluate_ukds_event_ate import BOOTSTRAPS, METHODS, N_FOLDS, POOLED, PROPENSITY_FLOOR, SEED, interval
from evaluate_ukds_event_ate_benchmark import compare
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_window_aipw import bootstrap
from plot_ukds_sb_start_time import plot as plot_sb
from plot_ukds_cm_event_sensitivity import plot as plot_cm_influence


def outcomes(bundle, frame):
    sb, cm = bundle["full_sb"], bundle["full_cm"]
    kinds = bundle["sb_kind"]
    data = np.column_stack((sb[:, kinds == "sb_high"].mean(axis=1),
                            sb[:, kinds == "sb_low"].mean(axis=1),
                            cm[:, :, 0].mean(axis=1), cm[:, :, 3].mean(axis=1),
                            cm[:, :, 1].mean(axis=1), cm[:, :, 2].mean(axis=1)))
    return frame.join(pd.DataFrame(data, columns=(*POOLED, "cm_before_kwh", "cm_after_kwh"), index=frame.index))


def select(keys, targets, y, fits):
    rows = [keys.index(k) for k in targets]
    return y[:, rows], {name: (m0[:, rows], m1[:, rows], e) for name, (m0, m1, e) in fits.items()}


def windows(y, d, fits):
    keys = [*POOLED, "cm_before_kwh", "cm_after_kwh"]
    y_main, main_fits = select(keys, POOLED, y, fits)
    main = estimates(POOLED, y_main, d, main_fits)
    cm_keys = (*CM_WINDOWS, "cm_share_pp")
    y_cm, cm_fits = select(keys, cm_keys, y, fits)
    cm = estimates(cm_keys, y_cm, d, cm_fits, total=True)
    for k in ("cm_signal_kwh", "cm_share_pp"):
        assert cm[k] == main[k]
    return main, {k: cm[k] for k in (*CM_WINDOWS, "cm_net_kwh")}


def summarize_att(y, d, fit):
    p = np.clip(fit[2], PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    tau, draws = att_check(y, fit[0][:, :y.shape[1]], d, p / (1 - p))
    return {k: interval(tau[j], draws[:, j]) for j, k in enumerate(POOLED)}


def estimate(project, prepared, bundle, config):
    names = [*POOLED, "cm_before_kwh", "cm_after_kwh"]
    full = outcomes(bundle, pd.read_pickle(prepared / "features.pkl"))
    common_rows = bundle["common_rows"]
    history, core = bundle["history_names"].tolist(), config["core"]
    sample = full.iloc[common_rows]
    y, d, fits = fit_models(sample, history, [], bundle, np.ones(len(sample), dtype=bool), names)
    main, cm = windows(y, d, fits)
    prior = json.loads((project / "output/eda/ate-outcome-comparison.json").read_text())["results"]
    for key in POOLED:
        for name in fits:
            expected = prior[name][key]["event_only"]
            current = main[key]["models"][name]["aipw"]
            np.testing.assert_allclose(current["estimate"], expected["estimate"], atol=1e-12)
            np.testing.assert_allclose(current["ci95"], expected["ci95"], atol=1e-12)
    complete = bundle["complete_answers"][common_rows]
    survey_y, survey_d, survey_fits = fit_models(sample, history, core, bundle, complete, POOLED)
    survey = estimates(POOLED, survey_y, survey_d, survey_fits)
    full_y = full[list(POOLED)].to_numpy()
    full_d = full.index.str.startswith("D")
    wide_fit = boosted_nuisance(full[history], full_y, full_d)
    raw, raw_draws, adjusted, draws = compare(full_y, full_d, [wide_fit])
    wide = {key: {"unadjusted": interval(raw[j], raw_draws[:, j]),
                  **{method: interval(adjusted[0, METHODS.index(method), j], draws[:, 0, METHODS.index(method), j])
                     for method in ("aipw", "tmle")}} for j, key in enumerate(POOLED)}
    columns = [0, 2]
    hours = {"sb_high": [m["duration_hours"] for m in config["sb_rows"] if m["kind"] == "sb_high"],
             "cm": [m["duration_hours"] for m in config["cm_rows"]]}
    actual = np.column_stack((bundle["full_sb"][:, bundle["sb_kind"] == "sb_high"].sum(axis=1),
                              bundle["full_cm"][:, :, 0].sum(axis=1)))
    full_aggregate = impact(full_y[:, columns], actual, full_d,
                            (wide_fit[0][:, columns], wide_fit[1][:, columns], wide_fit[2]), hours)
    common_aggregate = {name: impact(y[:, columns], actual[common_rows], d,
                                    (m0[:, columns], m1[:, columns], e), hours)
                        for name, (m0, m1, e) in fits.items()}
    return {"definition": "Electricity use or share measured in the observed event windows.",
            "households": population(d), "households_with_nine_answers": population(survey_d),
            "full_households": population(full_d), "bootstrap_draws": BOOTSTRAPS,
            "outcomes": main, "cm": cm, "survey": survey, "full_handcrafted": wide,
            "full_att": summarize_att(full_y, full_d, wide_fit),
            "common_cnn16_att": summarize_att(y[:, :4], d, fits["cnn16"]),
            "aggregate": {"full_handcrafted": full_aggregate, **common_aggregate}}


def timing(bundle, config):
    y = bundle["sb_y"]
    d = bundle["dynamic"]
    x = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    scores = np.empty_like(y)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for train, test in folds.split(x, d):
        fit = nuisance(x.iloc[train], y[train], d[train], x.iloc[test])
        scores[test] = dr_scores(y[test], d[test], fit)
    start = {kind: {str(h): {} for h in hours} for kind, hours in
             (("sb_high", (3, 6, 12)), ("sb_low", (3, 6, 12, 24)))}
    duration = json.loads(json.dumps(start))
    for kind, durations in start.items():
        for h, cells in durations.items():
            selected = [j for j, row in enumerate(config["sb_rows"])
                        if row["kind"] == kind and row["duration_hours"] == int(h)]
            keys = sorted({config["sb_rows"][j]["start_hour"] for j in selected})
            groups = [[j for j in selected if config["sb_rows"][j]["start_hour"] == hour] for hour in keys]
            means = np.column_stack([scores[:, indices].mean(axis=1) for indices in [selected, *groups]])
            draws = bootstrap(means, d)
            point = means.mean(axis=0)
            for i, (hour, group) in enumerate(zip(keys, groups, strict=True), start=1):
                cells[f"{hour:02}:00"] = {"events": len(group),
                                          "kwh_per_hour": interval(point[i] / int(h), draws[:, i] / int(h))}
            duration[kind][h] = {"events": len(selected), "kwh_per_event": interval(point[0], draws[:, 0]),
                                 "kwh_per_hour": interval(point[0] / int(h), draws[:, 0] / int(h))}
    return {"signals": start, "duration": duration,
            "method": "Cross-fitted AIPW with 206 handcrafted features, logistic propensity and ridge event outcomes."}


def influence(bundle, config):
    y = bundle["cm_y"]
    d = bundle["dynamic"]
    gaps = y[d].mean(axis=0) - y[~d].mean(axis=0)
    dates = [nt["day"] for nt in config["cm_rows"]]
    household_means = y.mean(axis=1)
    group_means = {mask: household_means[d == mask].mean(axis=0) for mask in (False, True)}
    drop_household = np.empty_like(household_means)
    for mask, sign in ((False, -1), (True, 1)):
        subset = household_means[d == mask]
        dropped_mean = (subset.sum(axis=0) - subset) / (len(subset) - 1)
        drop_household[d == mask] = sign * (dropped_mean - group_means[not mask])

    result = {}
    for j, (key, values) in enumerate(zip(("cm_signal_kwh", "cm_share_pp"), gaps.T, strict=True)):
        omitted = (values.sum() - values) / (len(values) - 1)
        result[key] = {"contrasts": {"all": {"by_event": dict(zip(dates, values.tolist())),
                                             "raw": float(values.mean()),
                                             "leave_one_event_out": {"min": {"gap": float(omitted.min())},
                                                                     "max": {"gap": float(omitted.max())}},
                                             "leave_one_household_out": [
                                                 float(drop_household[:, j].min()),
                                                 float(drop_household[:, j].max()),
                                             ]}}}
    return {"metrics": result}


def write(output, payload):
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--mode", choices=("main", "timing"), required=True)
    args = parser.parse_args()
    base = args.prepared
    metadata = json.loads((base / "calendar.json").read_text())
    with np.load(base / "fold-inputs.npz") as bundle:
        if args.mode == "main":
            result = estimate(args.project, base, bundle, metadata)
            write(base / "event-only-ate.json", result)
            plot(result, base / "cm-event-only-windows.png")
        else:
            timed = base / "event-only-sb-timing.json"
            omitted = base / "event-only-cm-influence.json"
            write(timed, timing(bundle, metadata))
            write(omitted, influence(bundle, metadata))
            plot_sb(timed, base / "sb-event-only-start-time.png")
            plot_cm_influence(omitted, base / "cm-event-only-influence.png")
