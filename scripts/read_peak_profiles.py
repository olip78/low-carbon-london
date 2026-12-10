"""Read daily profiles and event windows for the high-price forecast comparison."""
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from build_ukds_daily_features import HOLIDAYS as HOLIDAYS_2012, interpolate_short_gaps, load_window
from evaluate_ukds_event_tlearner import END, HALF_HOUR, MID, PAD, START, match, read_calendar
from evaluate_ukds_load_did import london_start
from evaluate_ukds_sb_event_prediction import HOLIDAYS


def read_block(archive, member, start, end, lower, upper):
    padded = pd.date_range(max(lower, start - PAD) + HALF_HOUR, min(upper, end + PAD), freq=HALF_HOUR)
    ids, values = load_window(archive, member, padded)
    interpolate_short_gaps(values)
    mask = (padded > start) & (padded <= end)
    return ids, padded[mask], values[mask].astype(np.float32)


def daily(dates, values):
    local = london_start(dates)
    day_keys = local.normalize()
    days = pd.DatetimeIndex(day_keys.unique())
    positions = [np.flatnonzero(day_keys == day) for day in days]
    valid = np.array([len(slots) == 48 for slots in positions])
    selected = np.stack([slots for slots in positions if len(slots) == 48])
    hh = local[selected.ravel()]
    np.testing.assert_array_equal((hh.hour * 2 + hh.minute // 30).to_numpy(), np.tile(np.arange(48), valid.sum()))
    return days[valid], values[selected].transpose(2, 0, 1)


def evaluate(project, destination):
    baseline_start = pd.Timestamp("2012-07-01")
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for mode, suffix in (("flat", "n"), ("dynamic", "d")):
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{suffix}.csv")]
            ids, baseline_dates, baseline = read_block(archive, member, baseline_start, START, baseline_start, START)
            first_ids, first_dates, first = read_block(archive, member, START, MID, START, END)
            second_ids, second_dates, second = read_block(archive, member, MID, END, START, END)
            if not ids.equals(first_ids) or not ids.equals(second_ids):
                raise ValueError("Missing or reordered meter columns")
            dates = first_dates.append(second_dates)
            annual = np.concatenate((first, second))
            del first, second
            complete = np.isfinite(annual).all(axis=0)
            history_days, past = daily(baseline_dates, baseline[:, complete])
            days, outcomes = daily(dates, annual[:, complete])
            history_weekend = (history_days.dayofweek >= 5) | history_days.isin(pd.to_datetime(HOLIDAYS_2012))
            complete_history = np.isfinite(past).all(axis=2)
            keep = np.logical_and.reduce([complete_history[:, mask].sum(axis=1) >= 14
                                          for mask in (~history_weekend, history_weekend)])
            np.savez(destination / f"{mode}.npz", ids=ids.to_numpy(dtype=str)[complete][keep],
                     history_days=history_days.to_numpy(), days=days.to_numpy(),
                     history=past[keep], outcomes=outcomes[keep])
            print(mode, int(keep.sum()), "of", int(complete.sum()), flush=True)
            del baseline, annual, past, outcomes

    calendar = read_calendar(project)
    events, excluded = match(calendar, dates)
    prior = json.loads((project / "output/eda/event-tlearner.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected event calendar")
    records = []
    for meta, windows, _ in events:
        if meta["kind"] not in ("sb_high", "cm"):
            continue
        local = london_start(windows[0])
        slots = [(day.strftime("%Y-%m-%d"), day.hour * 2 + day.minute // 30) for day in local]
        records.append({**meta, "slots": slots})
    from plot_ukds_tariff_signals import BASE
    signal_days = sorted(set(calendar.loc[calendar["Price"].ne(BASE), "day"].dt.strftime("%Y-%m-%d")))
    (destination / "peak-calendar.json").write_text(json.dumps({"events": records, "signal_days": signal_days}))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), Path(sys.argv[2]))
