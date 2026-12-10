"""Estimate household responses to SB and CM price events with XGBoost T-learners."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import StratifiedKFold

from build_ukds_daily_features import HALF_HOUR, interpolate_short_gaps, load_window
from evaluate_ukds_2013_uplift import END, MID, PAD, START, metrics
from evaluate_ukds_cost_forecast import CATEGORICAL_SURVEY, NUMERIC_SURVEY
from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_tariff_did import N_FOLDS, SEED
from evaluate_ukds_xgb_flexibility import fit_xgb
from plot_ukds_tariff_signals import BASE, HIGH, LOW, read_calendar

KINDS = ("sb_high", "sb_low", "cm")
NEIGHBOR_SLOTS = 6


def make_events(schedule):
    tagged = schedule.dropna(subset="Event_tags")
    events = []
    cm_waves = []
    for day, rows in tagged.groupby("day"):
        tag, = rows["Event_tags"].unique()
        if tag == "CM":
            high = rows.loc[rows["Price"].eq(HIGH), "local"]
            if high.empty or set(rows["Price"]) != {HIGH, LOW}:
                raise ValueError(f"Unexpected CM tariff on {day}")
            before = rows.loc[rows["Price"].eq(LOW) & rows["local"].lt(high.min()), "local"]
            after = rows.loc[rows["Price"].eq(LOW) & rows["local"].gt(high.max()), "local"]
            if len(before) + len(high) + len(after) != len(rows) or before.empty or after.empty:
                raise ValueError(f"CM window misclassified on {day}")
            if not cm_waves or day - cm_waves[-1][-1][0] != pd.Timedelta(days=1):
                cm_waves.append([])
            cm_waves[-1].append((day, high.tolist(), before.tolist(), after.tolist()))
        else:
            window = rows["local"]
            kind = "sb_high" if tag.startswith("H") else "sb_low"
            if kind == "sb_low" and not tag.startswith("L"):
                raise ValueError(f"Unknown signal {tag}")
            before = pd.date_range(end=window.min() - HALF_HOUR, periods=NEIGHBOR_SLOTS, freq=HALF_HOUR)
            after = pd.date_range(start=window.max() + HALF_HOUR, periods=NEIGHBOR_SLOTS, freq=HALF_HOUR)
            events.append((kind, tag, day, [window.tolist(), before.tolist(), after.tolist()]))
    for wave in cm_waves:
        windows = [sum((item[i] for item in wave), []) for i in range(1, 4)]
        events.append(("cm", f"{len(wave)}_day", wave[0][0], windows))
    return events


def match(schedule, dates, *, eligible_reference_days=None):
    counts = schedule["local"].value_counts()
    unique = schedule.loc[schedule["local"].map(counts).eq(1)].set_index("local").sort_index()
    signal_days = set(schedule.loc[schedule["Price"].ne(BASE), "day"])
    resolved, excluded = [], []
    for kind, tag, day, windows in make_events(schedule):
        group = pd.DatetimeIndex(np.concatenate(windows))
        nominal_prices = ([HIGH] if kind == "sb_high" else [LOW] if kind == "sb_low" else [HIGH])
        side_price = LOW if kind == "cm" else BASE
        expected = np.repeat(nominal_prices + [side_price, side_price], list(map(len, windows)))
        labels = {"kind": kind, "tag": tag, "day": str(day.date())}
        if (not group.is_unique or not unique["Price"].reindex(group).eq(expected).all()
                or not unique["gmt_end"].reindex(group).isin(dates).all()):
            excluded.append({**labels, "reason": "Incomplete windows or adjacent hours were not at the expected rate"})
            continue

        controls = []
        for step in (1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8):
            mapped = group + pd.Timedelta(weeks=step)
            rows = unique.reindex(mapped)
            if not rows["Price"].eq(BASE).all() or not rows["gmt_end"].isin(dates).all():
                continue
            nearby = set(rows["day"])
            if eligible_reference_days is not None and not nearby.issubset(eligible_reference_days):
                continue
            if (nearby | {d + pd.Timedelta(days=1) for d in nearby}) & signal_days:
                continue
            controls.append((step, rows["gmt_end"].tolist()))
        # Prefer one date on either side of the event, if available.
        earlier = next((x for x in controls if x[0] < 0), None)
        later = next((x for x in controls if x[0] > 0), None)
        chosen = [earlier, later] if earlier and later else controls[:2]
        if not chosen:
            excluded.append({**labels, "reason": "No comparable no-signal dates within eight weeks"})
            continue

        split_at = np.cumsum([len(x) for x in windows])[:-1]
        event_windows = np.split(unique.loc[group, "gmt_end"].to_numpy(), split_at)
        reference_windows = [np.split(np.asarray(stamps, dtype="datetime64[ns]"), split_at)
                             for _, stamps in chosen]
        resolved.append(({**labels, "window_hours": [len(x) / 2 for x in windows],
                          "reference_days": [str((day + pd.Timedelta(weeks=step)).date()) for step, _ in chosen]},
                         event_windows, reference_windows))
    return resolved, excluded


def measure(project, dates, events):
    row, col = [], []
    for _, event, references in events:
        for comparison in (event, *references):
            for window in comparison:
                col.append(dates.get_indexer(window))
                row.append(np.full(len(window), len(row)))
    indices = np.concatenate(col)
    if (indices < 0).any():
        raise ValueError("An event or reference interval falls outside meter coverage")
    weights = csr_matrix((np.ones(len(indices)), (np.concatenate(row), indices)), shape=(len(row), len(dates)))

    columns = []
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group in ("n", "d"):
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group}.csv")]
            table, complete = None, None
            for start, end in ((START, MID), (MID, END)):
                chunk = pd.date_range(max(START, start - PAD) + HALF_HOUR, min(END, end + PAD), freq=HALF_HOUR)
                ids, readings = load_window(archive, member, chunk)
                interpolate_short_gaps(readings)
                used = (chunk > start) & (chunk <= end)
                section = dates.get_indexer(chunk[used])
                chunk_complete = np.isfinite(readings[used]).all(axis=0)
                aggregates = weights[:, section] @ readings[used]
                del readings
                if table is None:
                    table, complete = aggregates, chunk_complete
                    index = ids
                else:
                    if not index.equals(ids):
                        raise ValueError("Meter columns changed during the year")
                    table += aggregates
                    complete &= chunk_complete
            columns.append(pd.DataFrame(table[:, complete], columns=index[complete]))
    return pd.concat(columns, axis=1, verify_integrity=True)


def iter_event_outcomes(measurements, events):
    offset = 0
    for event, windows, references in events:
        count = 1 + len(references)
        energy = measurements.iloc[offset:offset + 3 * count].to_numpy().reshape(count, 3, -1)
        offset += 3 * count
        delta = energy[0] - energy[1:].mean(axis=0)
        if event["kind"] == "cm":
            total = energy.sum(axis=1)
            shares = np.divide(100 * energy[:, 0], total,
                               out=np.full(total.shape, np.nan), where=total > 0)
            delta = np.vstack((delta, shares[0] - shares[1:].mean(axis=0)))
        yield event, delta


def outcomes(measurements, events):
    result = {kind: [] for kind in KINDS}
    for event, delta in iter_event_outcomes(measurements, events):
        result[event["kind"]].append(delta)
    columns = {}
    for kind, values in result.items():
        labels = ["signal_kwh", "before_kwh", "after_kwh"]
        if kind == "cm":
            labels.append("share_pp")
        for label, per_household in zip(labels, np.mean(values, axis=0)):
            columns[f"{kind}_{label}"] = per_household
    return pd.DataFrame(columns, index=measurements.columns).sort_index()


def crossfit_tlearner(frame, columns, targets, d):
    x = frame[columns]
    y = frame[targets].to_numpy()
    predictions = np.empty((len(x), y.shape[1], 2))
    baseline = np.empty_like(y)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(x, d):
        for j in (0, 1):
            train = training[d[training] == j]
            test = validation[d[validation] == j]
            baseline[test] = y[train].mean(axis=0)
            for i, target in enumerate(y.T):
                model = fit_xgb(x.iloc[train], target[train], ())
                predictions[validation, i, j] = model.predict(x.iloc[validation])

    tau = predictions[:, :, 1] - predictions[:, :, 0]
    result = {}
    for i, key in enumerate(targets):
        result[key] = {
            "ate": float(tau[:, i].mean()),
            "att": float(tau[d, i].mean()),
            "factual_prediction": {
                name: metrics(y[use, i], predictions[use, i, j], baseline[use, i])
                for name, use, j in (("control", ~d, 0), ("dynamic", d, 1))
            },
        }
        # The imported metric helper labels values as pp for the annual-share analysis.
        for group in result[key]["factual_prediction"].values():
            for estimator, scores in group.items():
                group[estimator] = {key.removesuffix("_pp"): score for key, score in scores.items()}
    return result


def fit_models(frame, columns, targets, d):
    result = crossfit_tlearner(frame, columns, targets, d)
    for kind in KINDS:
        seconds = [result[f"{kind}_{window}_kwh"] for window in ("signal", "before", "after")]
        result[f"{kind}_net_kwh"] = {key: sum(item[key] for item in seconds) for key in ("ate", "att")}
    return result


def feature_sets(directory, y):
    daily = pd.read_csv(directory / "baseline_daily_features.csv", index_col="Household_id")
    weekly = pd.read_parquet(directory / "baseline_weekly_flexibility.parquet")
    survey = list(CATEGORICAL_SURVEY + NUMERIC_SURVEY)
    survey_values = pd.read_csv(directory / "households.csv", usecols=["Household_id", *survey],
                                index_col="Household_id")
    daily_features = select_variants(daily)
    flex = weekly.columns[~weekly.columns.str.endswith("_valid_weeks")].tolist()
    history = daily_features["volume_and_shape"] + flex
    frame = y.join(daily, validate="one_to_one").join(weekly, validate="one_to_one").join(
        survey_values, validate="one_to_one")
    sets = {"volume": daily_features["volume"], "shape_and_variability": daily_features["shape"] + flex,
            "history": history, "survey": survey, "history_and_survey": history + survey}
    return frame, sets


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    y = outcomes(measure(project, dates, events), events)
    frame, sets = feature_sets(project / "data/processed/ukds-7857", y.dropna())
    d = frame.index.str.startswith("D")
    observed = frame.loc[d, y.columns].mean() - frame.loc[~d, y.columns].mean()
    return {
        "households": {"dynamic": int(d.sum()), "control": int((~d).sum())},
        "excluded_households_for_undefined_share": int(len(y) - len(frame)),
        "folds": N_FOLDS,
        "used_events": [details for details, _, _ in events],
        "excluded_events": excluded,
        "observed_difference": observed.to_dict(),
        "models": {name: {"features": columns, "outcomes": fit_models(frame, columns, y.columns, d)}
                   for name, columns in sets.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
