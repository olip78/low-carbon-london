"""Prepare observed signal-window levels on the established trial calendar and samples."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_cnn16_ate import common_sample, population
from evaluate_ukds_event_ate import END, HALF_HOUR, START
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_load_did import london_start


def extract(readings, events):
    sb, cm, sb_rows, cm_rows = [], [], [], []
    offset = 0
    for meta, windows, references in events:
        # The first three rows contain the observed event; remaining rows are reference windows.
        energy = readings.iloc[offset:offset + 3].to_numpy().T
        offset += 3 * (1 + len(references))
        local = london_start(windows[0])
        entry = {**meta, "start_hour": int(local[0].hour), "duration_hours": len(local) / 2}
        if meta["kind"] == "cm":
            total = energy.sum(axis=1)
            assert np.all(total > 0)
            cm.append(np.column_stack((energy, 100 * energy[:, 0] / total)))
            cm_rows.append(entry)
        else:
            sb.append(energy[:, 0])
            sb_rows.append(entry)
    assert offset == len(readings)
    order = np.argsort([entry["day"] for entry in cm_rows])
    return np.array(sb).T, np.stack(cm, axis=1)[:, order], sb_rows, [cm_rows[i] for i in order]


def run(project, source, config_path, output):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    saved = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == saved["used_events"] and excluded == saved["excluded_events"]
    measurements = measure(project, dates, events)
    frame, history, _, core, complete, _ = household_features(project, outcomes(measurements, events))
    sb, cm, sb_rows, cm_rows = extract(measurements.loc[:, frame.index], events)
    common = common_sample(frame, history, source)
    indices = frame.index.get_indexer(common.index)
    assert population(frame.index.str.startswith("D")) == {"flat": 3071, "dynamic": 817}
    sb_kind = np.array([entry["kind"] for entry in sb_rows])
    np.testing.assert_array_equal(sb_kind, source["sb_kind"])
    np.testing.assert_array_equal([row["day"] for row in cm_rows], source["cm_days"])
    np.savez(output / "fold-inputs.npz", **{
        **{key: source[key] for key in source.files if key not in ("sb_y", "cm_y")},
        "sb_y": sb[indices], "cm_y": cm[indices][:, :, [0, 3]],
        "full_sb": sb, "full_cm": cm, "common_rows": indices,
        "complete_answers": complete.to_numpy(),
    })
    frame[[*history, *core]].to_pickle(output / "features.pkl")
    np.save(output / "households.npy", common.index.to_numpy(dtype=str))
    config = json.loads((config_path).read_text())
    config.update(sb_rows=sb_rows, cm_rows=cm_rows, core=core)
    (output / "calendar.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.previous) as old:
        run(args.project, old, args.previous.parent / "calendar.json", args.output)
