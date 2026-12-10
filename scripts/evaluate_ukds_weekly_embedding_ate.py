"""Check whether an eight-feature weekly encoder changes the trial ATE estimates."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import tensorflow as tf

from evaluate_ukds_ate_report import boosted_fold, household_features
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, METHODS, N_FOLDS, POOLED, PROPENSITY_FLOOR, SEED, START, interval
from evaluate_ukds_event_ate_benchmark import compare
from evaluate_ukds_event_survey_flag import diagnostics, flag_predictions
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_weekly_embedding import fit_profile_model, prepare_weeks


CM_WINDOWS = ("cm_before_kwh", "cm_signal_kwh", "cm_after_kwh")
ADJUSTED_METHODS = ("aipw", "tmle")
COMPARISONS = (("cnn8", "history"), ("cnn8_and_survey", "history_and_survey"),
               ("cnn8_and_survey", "cnn8"), ("history_and_survey", "history"))


def fit_sample(frame, history, survey, profiles, past_y, past_dev_y, *, include_cm):
    d = frame.index.str.startswith("D")
    keys = (*POOLED, "cm_before_kwh", "cm_after_kwh") if include_cm else POOLED
    y = frame[list(keys)].to_numpy()
    historical = frame[history]
    survey_data = frame[survey]
    names = ("history", "history_and_survey", "cnn8", "cnn8_and_survey")
    fitted = {name: (np.full_like(y, np.nan), np.full_like(y, np.nan), np.full(len(y), np.nan))
              for name in names}
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    epochs = []
    for fold, (train, test) in enumerate(folds.split(historical, d), start=1):
        fit, dev = train_test_split(train, test_size=.20, random_state=SEED, stratify=d[train])
        model, scale, epoch = fit_profile_model(8, SEED, profiles, past_y, past_dev_y, fit, dev)
        epochs.append(epoch)
        encoder = tf.keras.Model(model.input, model.get_layer("household_embedding").output)
        embedding = pd.DataFrame(encoder(profiles / scale, training=False).numpy(),
                                 index=frame.index).add_prefix("cnn_")
        variants = {
            "history": historical,
            "history_and_survey": historical.join(survey_data),
            "cnn8": embedding,
            "cnn8_and_survey": embedding.join(survey_data),
        }
        for name, x in variants.items():
            for destination, values in zip(fitted[name], boosted_fold(
                    x.iloc[train], y[train], d[train], x.iloc[test]), strict=True):
                destination[test] = values
        print(f"Completed household fold {fold}/{N_FOLDS} for {len(d)} households.", flush=True)
    if include_cm:
        answered = frame["has_selected_survey_response"].to_numpy(dtype=bool)
        fitted["answer_flag"] = flag_predictions(answered, y, d)
    if not all(np.isfinite(value).all() for fit in fitted.values() for value in fit):
        raise ValueError("Missing out-of-fold nuisance predictions")
    main = [keys.index(key) for key in POOLED]
    result = {
        "households": {"dynamic": int(d.sum()), "flat": int((~d).sum())},
        "survey_columns": len(survey),
        "encoder_epochs_by_fold": epochs,
        "diagnostics": {name: diagnostics((m0[:, main], m1[:, main], e), y[:, main], d)
                        for name, (m0, m1, e) in fitted.items()},
        "outcomes": summarize(y[:, main], d, fitted, main, POOLED),
    }
    if include_cm:
        # The report sums the three jointly bootstrapped window estimates for the total.
        cm_keys = (*CM_WINDOWS, "cm_share_pp")
        cm = [keys.index(key) for key in cm_keys]
        cm_results = summarize(y[:, cm], d, fitted, cm, cm_keys, include_total=True)
        for key in ("cm_signal_kwh", "cm_share_pp"):
            np.testing.assert_equal(cm_results[key], result["outcomes"][key])
        result["cm_windows"] = {key: cm_results[key] for key in (*CM_WINDOWS, "cm_net_kwh")}
    return result


def summarize(y, d, fitted, positions, keys, *, include_total=False):
    selected = [(m0[:, positions], m1[:, positions], e) for m0, m1, e in fitted.values()]
    raw, raw_draws, adjusted, draws = compare(y, d, selected)
    if include_total:
        keys = (*keys, "cm_net_kwh")
        raw = np.append(raw, raw[:3].sum())
        raw_draws = np.concatenate((raw_draws, raw_draws[:, :3].sum(axis=-1, keepdims=True)), axis=-1)
        adjusted = np.concatenate((adjusted, adjusted[..., :3].sum(axis=-1, keepdims=True)), axis=-1)
        draws = np.concatenate((draws, draws[..., :3].sum(axis=-1, keepdims=True)), axis=-1)
    result = {}
    columns = {name: i for i, name in enumerate(fitted)}
    for j, key in enumerate(keys):
        result[key] = {"unadjusted": interval(raw[j], raw_draws[:, j]), "models": {}, "paired_changes": {}}
        for name, index in columns.items():
            result[key]["models"][name] = {
                method: interval(adjusted[index, METHODS.index(method), j], draws[:, index, METHODS.index(method), j])
                for method in ADJUSTED_METHODS
            }
        for name, baseline in COMPARISONS:
            i, b = columns[name], columns[baseline]
            result[key]["paired_changes"][f"{name}_minus_{baseline}"] = {
                method: interval(adjusted[i, m, j] - adjusted[b, m, j], draws[:, i, m, j] - draws[:, b, m, j])
                for method in ADJUSTED_METHODS for m in (METHODS.index(method),)
            }
    return result


def evaluate(project, cache):
    profiles, past_y, past_dev_y, _, _, ids, _ = prepare_weeks(cache)
    index = pd.Index(ids)
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    frame, history, survey, core, complete, _ = household_features(
        project, outcomes(measure(project, dates, events), events))
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())
    for name, population in (("full_sample", frame), ("nine_answers", frame.loc[complete])):
        d = population.index.str.startswith("D")
        assert reference[name]["households"] == {"dynamic": int(d.sum()), "flat": int((~d).sum())}
        raw = population.loc[d, list(POOLED)].mean() - population.loc[~d, list(POOLED)].mean()
        np.testing.assert_allclose(raw, [reference[name]["outcomes"][key]["unadjusted"]["estimate"]
                                        for key in POOLED], atol=1e-10)
    samples = {
        "cnn_eligible": (frame.loc[frame.index.intersection(index)], [*survey, "has_selected_survey_response"]),
        "cnn_eligible_nine_answers": (frame.loc[complete].loc[lambda x: x.index.intersection(index)], core),
    }
    results = {}
    for name, (sample, questionnaire) in samples.items():
        pairing = index.get_indexer(sample.index)
        is_main = name == "cnn_eligible"
        results[name] = fit_sample(sample, history, questionnaire, profiles[pairing], past_y[pairing],
                                   past_dev_y[pairing], include_cm=is_main)
    uplift = json.loads((project / "output/eda/weekly-embedding-uplift.json").read_text())
    assert results["cnn_eligible"]["households"] == uplift["households"]
    assert results["cnn_eligible"]["encoder_epochs_by_fold"] == uplift["encoder"]["epochs_by_household_fold"]
    return {
        "events": dict(Counter(meta["kind"] for meta, _, _ in events)),
        "n_folds": N_FOLDS, "bootstrap_draws": BOOTSTRAPS, "propensity_floor": PROPENSITY_FLOOR,
        "encoder_dimensions": 8, "historical_features": len(history),
        "interval_method": "Paired tariff-stratified household bootstrap conditional on the calendar and nuisance fits.",
        "report_reference": {name: {"households": ref["households"], "outcomes": ref["outcomes"]}
                             for name, ref in ((key, reference[key]) for key in ("full_sample", "nine_answers"))},
        "samples": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    result = evaluate(args.project, args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
