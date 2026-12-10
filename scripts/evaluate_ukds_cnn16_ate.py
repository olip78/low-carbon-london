"""Estimate event ATE using the same forecast-trained CNN-16 and folds as uplift."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from evaluate_ukds_ate_report import boosted_fold, household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, METHODS, N_FOLDS, POOLED, SEED, START, interval
from evaluate_ukds_event_ate_benchmark import compare
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar

CM_WINDOWS = ("cm_before_kwh", "cm_signal_kwh", "cm_after_kwh")
ADJUSTED = ("aipw", "tmle")


def fit_models(frame, history, core, bundle, selected, keys):
    sample = frame.loc[selected]
    y = sample[list(keys)].to_numpy()
    d = sample.index.str.startswith("D")
    positions = np.full(len(frame), -1)
    positions[selected] = np.arange(len(sample))
    names = ("handcrafted", "cnn16")
    if core:
        names += ("survey", "handcrafted_survey", "cnn16_survey")
    fits = {name: (np.full_like(y, np.nan), np.full_like(y, np.nan), np.full(len(y), np.nan)) for name in names}
    for fold in range(1, N_FOLDS + 1):
        train, test = (positions[bundle[f"{part}_{fold}"]] for part in ("train", "test"))
        train, test = train[train >= 0], test[test >= 0]
        cnn = pd.DataFrame(bundle[f"recentcnn16_{fold}"][selected], index=sample.index).add_prefix("cnn_")
        variants = {"handcrafted": sample[history], "cnn16": cnn}
        if core:
            variants.update(survey=sample[core], handcrafted_survey=sample[history + core],
                            cnn16_survey=cnn.join(sample[core]))
        for name, x in variants.items():
            predicted = boosted_fold(x.iloc[train], y[train], d[train], x.iloc[test])
            for output, value in zip(fits[name], predicted, strict=True):
                output[test] = value
        print(f"Fold {fold}/{N_FOLDS} for {len(sample)} households.", flush=True)
    assert all(np.isfinite(item).all() for fit in fits.values() for item in fit)
    return y, d, fits


def estimates(keys, y, d, fits, *, total=False):
    raw, raw_draws, adjusted, draws = compare(y, d, list(fits.values()))
    if total:
        keys = (*keys, "cm_net_kwh")
        raw = np.append(raw, raw[:3].sum())
        raw_draws = np.concatenate((raw_draws, raw_draws[:, :3].sum(axis=-1, keepdims=True)), axis=-1)
        adjusted = np.concatenate((adjusted, adjusted[..., :3].sum(axis=-1, keepdims=True)), axis=-1)
        draws = np.concatenate((draws, draws[..., :3].sum(axis=-1, keepdims=True)), axis=-1)
    combos = [("cnn16", "handcrafted")]
    if "survey" in fits:
        combos += [("handcrafted_survey", "handcrafted"), ("cnn16_survey", "cnn16")]
    columns = {name: index for index, name in enumerate(fits)}
    result = {}
    for j, key in enumerate(keys):
        result[key] = {"unadjusted": interval(raw[j], raw_draws[:, j]), "models": {}, "paired_changes": {}}
        for method in ADJUSTED:
            m = METHODS.index(method)
            for name, i in columns.items():
                result[key]["models"].setdefault(name, {})[method] = interval(adjusted[i, m, j], draws[:, i, m, j])
            for name, base in combos:
                i, b = columns[name], columns[base]
                result[key]["paired_changes"].setdefault(f"{name}_minus_{base}", {})[method] = interval(
                    adjusted[i, m, j] - adjusted[b, m, j], draws[:, i, m, j] - draws[:, b, m, j])
    return result


def population(d):
    return {"dynamic": int(d.sum()), "flat": int((~d).sum())}


def common_sample(frame, history, bundle):
    # The fold archive stores rows but omits IDs. Match the exact numeric historical vectors.
    numeric = frame[history].astype(float)
    archive = pd.DataFrame(bundle["manual"], columns=history)
    actual = pd.util.hash_pandas_object(numeric, index=False)
    saved = pd.util.hash_pandas_object(archive, index=False)
    candidates = actual.loc[actual.isin(saved)]
    assert candidates.is_unique and saved.is_unique and len(candidates) == len(saved)
    lookup = pd.Series(candidates.index, index=candidates.to_numpy())
    sample = frame.loc[lookup.loc[saved.to_numpy()]].copy()
    np.testing.assert_equal(sample[history].to_numpy(dtype=float), bundle["manual"])
    np.testing.assert_equal(sample.index.str.startswith("D"), bundle["dynamic"])
    return sample


def run(project, bundle):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == prior["used_events"] and excluded == prior["excluded_events"]
    frame, history, _, core, complete, _ = household_features(
        project, outcomes(measure(project, dates, events), events))
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())["full_sample"]
    assert population(frame.index.str.startswith("D")) == reference["households"]
    sample = common_sample(frame, history, bundle)
    assert population(sample.index.str.startswith("D")) == {"dynamic": 705, "flat": 2600}
    assert bundle["recentcnn16_1"].shape == (len(sample), 16)
    sb = bundle["sb_y"]
    expected = np.column_stack((sb[:, bundle["sb_kind"] == "sb_high"].mean(axis=1),
                                sb[:, bundle["sb_kind"] == "sb_low"].mean(axis=1),
                                bundle["cm_y"].mean(axis=1)))
    np.testing.assert_allclose(sample[list(POOLED)], expected, atol=1e-10)
    keys = (*POOLED, "cm_before_kwh", "cm_after_kwh")
    y, d, fits = fit_models(sample, history, [], bundle, np.ones(len(sample), dtype=bool), keys)

    def select(keys_to_keep):
        ids = [keys.index(key) for key in keys_to_keep]
        return y[:, ids], {name: (m0[:, ids], m1[:, ids], e) for name, (m0, m1, e) in fits.items()}

    y_main, nuisance = select(POOLED)
    main = estimates(POOLED, y_main, d, nuisance)
    cm_keys = (*CM_WINDOWS, "cm_share_pp")
    y_cm, cm_fits = select(cm_keys)
    cm = estimates(cm_keys, y_cm, d, cm_fits, total=True)
    assert cm["cm_signal_kwh"] == main["cm_signal_kwh"]
    assert cm["cm_share_pp"] == main["cm_share_pp"]
    complete = complete.loc[sample.index].to_numpy()
    assert complete.sum() == 1314
    survey_y, survey_d, survey_fits = fit_models(sample, history, core, bundle, complete, POOLED)
    return {
        "definition": "ATE on event-window outcome minus the corresponding outcome on matched no-signal days.",
        "events": dict(Counter(meta["kind"] for meta, _, _ in events)),
        "households": population(d), "households_with_nine_answers": population(survey_d),
        "household_folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS, "seed": SEED,
        "embedding": "16-feature two-branch next-week forecaster; fold-specific pre-trial embedding as in uplift",
        "interval_method": "Paired tariff-stratified household bootstrap conditional on fixed calendar and nuisance fits.",
        "propensity_auc": {name: float(roc_auc_score(d, fit[2])) for name, fit in fits.items()},
        "outcomes": main, "cm": {key: cm[key] for key in (*CM_WINDOWS, "cm_net_kwh")},
        "survey": estimates(POOLED, survey_y, survey_d, survey_fits),
        "full_sample_handcrafted_reference": {key: reference["outcomes"][key]["history"] for key in POOLED},
    }


def plot(result, output, **kwargs):
    from evaluate_ukds_cm_load_shift import plot as plot_cm

    payload = {"results": {key: {"aipw": value["models"]["cnn16"]["aipw"]}
                           for key, value in result["cm"].items()}}
    plot_cm(payload, output, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--fold-inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.fold_inputs) as archive:
        result = run(args.project, archive)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(result, args.output.with_suffix(".png"),
         subtitle="Event use minus matched no-signal use · 13 CM events")
