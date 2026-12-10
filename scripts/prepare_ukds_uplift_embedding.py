"""Build temporary event arrays and fold-specific pre-trial CNN representations."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import tensorflow as tf

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import END, HALF_HOUR, SEED, START
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar
from evaluate_ukds_sb_event_prediction import event_record
from evaluate_ukds_sb_temporal_uplift import CUTOFF, event_summary, split_calendar
from evaluate_ukds_sb_uplift import OUTER_FOLDS, historical_load
from evaluate_ukds_weekly_embedding import fit_profile_model, prepare_weeks


def prepare(project, cache, destination, widths=(8,), *, extra_profile_fitter=None):
    profiles, past_y, past_dev_y, _, _, ids, _ = prepare_weeks(cache)
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == prior["used_events"] and excluded == prior["excluded_events"]
    sb_early, sb_late, dropped = split_calendar(events, CUTOFF)
    readings = measure(project, dates, events)
    frame, history, _, _, _, _ = household_features(project, outcomes(readings, events))
    reference = json.loads((output / "cm-event-xlearner.json").read_text())["calendar"]
    index = pd.Index(ids)
    frame = frame.loc[frame.index.intersection(index)]
    positions = index.get_indexer(frame.index)
    profiles, past_y, past_dev_y = (values[positions] for values in (profiles, past_y, past_dev_y))
    dynamic = frame.index.str.startswith("D")
    subset = frame[history]
    metadata = {
        "households": {"dynamic": int(dynamic.sum()), "flat": int((~dynamic).sum())},
        "sb_calendar": {"cutoff": CUTOFF, "early": event_summary(events, sb_early),
                        "late": event_summary(events, sb_late), "purged": event_summary(events, dropped)},
        "cm_calendar": reference,
    }
    metadata["encoder_epochs"] = {str(width): [] for width in widths}
    uplift = json.loads((output / "weekly-embedding-uplift.json").read_text())
    assert metadata["households"] == uplift["households"]

    sb_indices, sb_meta, sb_values, cm_meta, cm_values = [], [], [], [], []
    for i, (event, (meta, delta)) in enumerate(zip(
            events, iter_event_outcomes(readings.loc[:, frame.index], events), strict=True)):
        if meta["kind"] == "cm":
            cm_meta.append(meta)
            cm_values.append(delta[[0, 3]].T)
        else:
            sb_indices.append(i)
            sb_meta.append(meta)
            sb_values.append(delta[0])
    del readings
    early, late = (np.array([sb_indices.index(i) for i in positions]) for positions in (sb_early, sb_late))
    sb_z = pd.DataFrame([{**event_record(events[i][0], events[i])["attributes"],
                          "high_price": int(events[i][0]["kind"] == "sb_high")} for i in sb_indices])
    cm_ids = np.argsort([meta["day"] for meta in cm_meta])
    cm_meta = [cm_meta[i] for i in cm_ids]
    cm_days = np.array([meta["day"] for meta in cm_meta])
    cm_early = np.flatnonzero(np.isin(cm_days, reference["early_days"]))
    cm_late = np.flatnonzero(np.isin(cm_days, reference["late_days"]))
    assert len(cm_meta) == 13 and len(cm_early) == 9 and len(cm_late) == 4

    payload = {
        "manual": subset.to_numpy(dtype=float), "history_names": np.array(history),
        "dynamic": dynamic, "sb_y": np.array(sb_values).T, "sb_z": sb_z.to_numpy(dtype=np.float32),
        "sb_kind": np.array([meta["kind"] for meta in sb_meta]),
        "sb_months": np.array([meta["day"][:7] for meta in sb_meta]),
        "sb_early": early, "sb_late": late, "sb_history": historical_load(frame, [events[i] for i in sb_indices]),
        "cm_y": np.stack([cm_values[i] for i in cm_ids], axis=1),
        "cm_early": cm_early, "cm_late": cm_late, "cm_days": cm_days,
        "cm_z": np.array([meta["window_hours"] for meta in cm_meta]),
    }
    outer = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(outer.split(subset, dynamic), start=1):
        fit, dev = train_test_split(train, test_size=.20, random_state=SEED, stratify=dynamic[train])
        for width in widths:
            model, scale, epoch = fit_profile_model(width, SEED, profiles, past_y, past_dev_y, fit, dev)
            metadata["encoder_epochs"][str(width)].append(epoch)
            if width == 8:
                assert epoch == uplift["encoder"]["epochs_by_household_fold"][fold - 1]
            encoder = tf.keras.Model(model.input, model.get_layer("household_embedding").output)
            key = "cnn" if width == 8 else f"cnn{width}"
            payload[f"{key}_{fold}"] = encoder(profiles / scale, training=False).numpy()
        if extra_profile_fitter is not None:
            payload.update(extra_profile_fitter(frame.index, fit, dev, test, fold))
        payload[f"train_{fold}"], payload[f"test_{fold}"] = train, test
        print(f"Prepared fold {fold}/{OUTER_FOLDS}.", flush=True)
    np.savez(destination / "fold-inputs.npz", **payload)
    np.save(destination / "households.npy", frame.index.to_numpy(dtype=str))
    (destination / "calendar.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--widths", type=int, nargs="+", choices=(8, 16, 32, 48, 64, 96), default=(8,))
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    prepare(args.project, args.cache, args.destination, args.widths)
