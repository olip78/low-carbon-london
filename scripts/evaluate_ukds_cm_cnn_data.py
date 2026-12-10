"""Load the CM trajectory inputs on the established complete-meter ATE sample."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from evaluate_ukds_event_tlearner import END, HALF_HOUR, MID, START, match, read_calendar
from read_peak_profiles import read_block


def prepare(project, output, *, event_only=False):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    event_report = json.loads((project / "output/eda/event-tlearner.json").read_text())
    assert [meta for meta, _, _ in events] == event_report["used_events"]
    assert excluded == event_report["excluded_events"]
    events = [(meta, windows, refs) for meta, windows, refs in events if meta["kind"] == "cm"]
    reference = json.loads((project / "output/eda/cm-load-shift.json").read_text())
    assert [meta for meta, _, _ in events] == reference["events"]
    slots, clock, sections, episodes, steps = [], [], [], [], []
    recent_dates = []
    for event_id, (meta, event, refs) in enumerate(events):
        first = pd.Timestamp(np.concatenate(event).min())
        last_context = first.normalize() - pd.Timedelta(days=1)
        recent_dates.append(pd.date_range(end=last_context, periods=7 * 48, freq=HALF_HOUR))
        for window_id in (1, 0, 2):  # Chronological price order within each CM day.
            stamps = event[window_id]
            slots.append((dates.get_indexer(stamps), [dates.get_indexer(r[window_id]) for r in refs]))
            clock.extend(stamps)
            sections.extend([window_id] * len(stamps))
            episodes.extend([event_id] * len(stamps))
            steps.extend(np.arange(len(stamps)) / len(stamps))
    recent = np.stack([dates.get_indexer(values) for values in recent_dates])
    assert (recent >= 0).all() and all((s >= 0).all() and (np.array(r) >= 0).all() for s, r in slots)

    history_start = pd.Timestamp("2012-07-02")
    history_end = pd.Timestamp("2012-12-31")  # Full 26 UTC weeks.
    rows = []
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for tariff in ("n", "d"):
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{tariff}.csv")]
            ids, baseline_dates, baseline = read_block(
                archive, member, history_start, history_end, history_start, history_end)
            first_ids, first_dates, first = read_block(archive, member, START, MID, START, END)
            second_ids, second_dates, second = read_block(archive, member, MID, END, START, END)
            assert ids.equals(first_ids) and ids.equals(second_ids)
            assert first_dates.append(second_dates).equals(dates)
            assert len(baseline_dates) == 26 * 7 * 48
            annual = np.concatenate((first, second))
            del first, second
            valid = np.isfinite(annual).all(axis=0)
            for _, windows, refs in events:
                for period in (windows, *refs):
                    valid &= annual[dates.get_indexer(np.concatenate(period))].sum(axis=0) > 0
            matrix = annual[:, valid]
            del annual
            delta = np.concatenate([matrix[s] - matrix[r].mean(axis=0) for s, r in slots]).T
            raw = np.concatenate([matrix[s] for s, _ in slots]).T if event_only else delta
            history = baseline[:, valid].T.reshape(valid.sum(), 26, 168, 2).sum(axis=-1)
            rows.append((ids[valid].to_numpy(dtype=str), history, raw, matrix[recent].transpose(2, 0, 1), delta))
            del matrix, baseline
            print(f"{tariff}: {valid.sum()} households, {np.isfinite(history).sum():,} baseline hours", flush=True)

    ids, history, y, context, delta = (np.concatenate(block) for block in zip(*rows, strict=True))
    order = np.argsort(ids)
    ids, history, y, context, delta = (array[order] for array in (ids, history, y, context, delta))
    dynamic = np.char.startswith(ids, "D")
    assert {"dynamic": int(dynamic.sum()), "flat": int((~dynamic).sum())} == reference["households"]
    episodes, sections = np.asarray(episodes), np.asarray(sections)
    for window, key in enumerate(("cm_signal_kwh", "cm_before_kwh", "cm_after_kwh")):
        avg = delta[:, sections == window].sum(axis=1, dtype=np.float64) / len(events)
        np.testing.assert_allclose(avg[dynamic].mean() - avg[~dynamic].mean(),
                                   reference["results"][key]["unadjusted"], atol=5e-8, rtol=0)
    np.savez(output, history=history, y=y, dynamic=dynamic, context=context, episodes=episodes,
             sections=sections, stamps=np.array(clock), steps=np.array(steps), event_only=np.array(event_only))
    print(f"Verified the report sample and all three raw estimates. Saved {y.shape[1]} event slots.", flush=True)


if __name__ == "__main__":
    import sys

    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
