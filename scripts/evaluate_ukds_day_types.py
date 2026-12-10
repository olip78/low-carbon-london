"""Build a historical day-shape dictionary and test its household features out of fold."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from build_ukds_daily_features import END as PRE_END, START as PRE_START, iter_household_profiles
from evaluate_ukds_event_ate import (
    END, HALF_HOUR, N_FOLDS, POOLED, SEED, START, feature_sets, match, measure,
    outcome_models, outcomes, read_calendar,
)
from evaluate_ukds_event_xgb_propensity import XGB_OPTIONS
from evaluate_ukds_tariff_did import preparation
from evaluate_ukds_weekly_stability import baseline_predictions


CLUSTERS = 8
MAX_FIT_DAYS = 60_000
MIN_KWH = .1


def load_day_shapes(project, *, start=PRE_START, end=PRE_END):
    parts, groups = [], []
    for ids, _, weekend, readings in iter_household_profiles(project, start, end):
        hourly = readings.reshape(len(ids), len(weekend), 24, 2).sum(axis=-1, dtype=np.float32)
        hourly -= hourly.min(axis=2, keepdims=True)
        excess = hourly.sum(axis=2, keepdims=True)
        np.divide(hourly, excess, out=hourly, where=excess >= MIN_KWH)
        hourly[(excess < MIN_KWH).squeeze(axis=2)] = np.nan
        parts.append(hourly)
        groups.extend(ids)
    return pd.Index(groups, name="Household_id"), np.concatenate(parts), weekend


def fit_dictionary(shapes, training):
    valid = np.isfinite(shapes[training, :, 0])
    rows, days = np.nonzero(valid)
    rng = np.random.default_rng(SEED)
    sample = rng.choice(len(rows), min(len(rows), MAX_FIT_DAYS), replace=False)
    x = shapes[training[rows[sample]], days[sample]]
    return MiniBatchKMeans(n_clusters=CLUSTERS, batch_size=2048, n_init=5, random_state=SEED).fit(x)


def encode(model, shapes, weekend, ids):
    valid = np.isfinite(shapes[..., 0])
    homes, days = np.nonzero(valid)
    order = np.argsort(model.cluster_centers_.argmax(axis=1), kind="stable")
    rank = np.argsort(order)
    labels = rank[model.predict(shapes[homes, days])]
    columns = {}
    counts_by_day = {}
    for kind, selected in (("weekday", ~weekend[days]), ("weekend_holiday", weekend[days])):
        flat = homes[selected] * CLUSTERS + labels[selected]
        counts = np.bincount(flat, minlength=len(shapes) * CLUSTERS).reshape(len(shapes), CLUSTERS)
        totals = counts.sum(axis=1, keepdims=True)
        shares = np.divide(counts, totals, out=np.full(counts.shape, np.nan), where=totals > 0)
        log_shares = np.log(np.where(shares > 0, shares, 1))
        for i in range(CLUSTERS):
            columns[f"{kind}_day_type_{i + 1}_share"] = shares[:, i]
        columns[f"{kind}_day_type_entropy"] = -np.sum(shares * log_shares, axis=1) / np.log(CLUSTERS)
        counts_by_day[kind] = counts
    return pd.DataFrame(columns, index=ids), counts_by_day, model.cluster_centers_[order]


def forecast_fold(train, test, y, treated):
    propensity = make_pipeline(preparation(train.columns), XGBClassifier(**XGB_OPTIONS))
    propensity.fit(train, treated)
    factual = np.empty((len(test), y.shape[1], 2))
    for j in range(y.shape[1]):
        flat, dynamic = outcome_models(train, y[:, j], treated)
        factual[:, j, 0] = flat.predict(test)
        factual[:, j, 1] = dynamic.predict(test)
    return propensity.predict_proba(test)[:, 1], factual


def score(y, treated, propensity, prediction, baseline):
    result = {"tariff_choice": {"roc_auc": roc_auc_score(treated, propensity),
                               "brier": brier_score_loss(treated, propensity)}, "outcome_prediction": {}}
    for group, mask in (("dynamic", treated), ("control", ~treated)):
        error = np.sqrt(np.mean((y[mask] - prediction[mask])**2, axis=0))
        null = np.sqrt(np.mean((y[mask] - baseline[mask])**2, axis=0))
        result["outcome_prediction"][group] = {
            label: {"rmse": float(rmse), "baseline_rmse": float(base), "relative_rmse_change": float(rmse / base - 1)}
            for label, rmse, base in zip(POOLED, error, null)
        }
    return result


def benchmark(project, ids, shapes, weekend):
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "weekly-stability-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, features = feature_sets(project / "data" / "processed" / "ukds-7857", outcomes(readings, events).dropna())
    y = frame[list(POOLED)].to_numpy()
    treated = frame.index.str.startswith("D")
    household_counts = {"dynamic": int(treated.sum()), "control": int((~treated).sum())}
    if household_counts != reference["households"]:
        raise ValueError("Unexpected change to the event analysis sample")
    positions = ids.get_indexer(frame.index)
    if (positions < 0).any():
        raise ValueError("Unexpected household keys")
    shapes = shapes[positions]
    history = frame[features["history"]]
    baseline = baseline_predictions(y, treated)
    variants = ("day_types", "history_and_day_types")
    predicted = {name: (np.empty(len(y)), np.empty_like(y)) for name in variants}
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(y, treated):
        dictionary = fit_dictionary(shapes, training)
        day_features, _, _ = encode(dictionary, shapes, weekend, frame.index)
        for name, x in zip(variants, (day_features, history.join(day_features))):
            p, factual = forecast_fold(x.iloc[training], x.iloc[validation], y[training], treated[training])
            predicted[name][0][validation] = p
            predicted[name][1][validation] = np.where(treated[validation, None], factual[..., 1], factual[..., 0])

    scores = {name: score(y, treated, p, forecast, baseline) for name, (p, forecast) in predicted.items()}
    old = reference["variants"]["history"]
    scores["history"] = {"tariff_choice": old["tariff_choice"]["xgboost"],
                         "outcome_prediction": old["outcome_prediction"]}
    return household_counts, scores


def plot_centers(centers, prevalence, path):
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.2), sharex=True, sharey=True, facecolor="#f5f7fa")
    fig.subplots_adjust(left=.085, right=.97, top=.77, bottom=.16, hspace=.45, wspace=.21)
    for i, (ax, profile, share) in enumerate(zip(axes.flat, centers, prevalence), start=1):
        ax.plot(np.arange(24) + .5, profile * 100, color="#425d85", linewidth=1.8)
        ax.fill_between(np.arange(24) + .5, profile * 100, color="#dce6f1")
        ax.set(title=f"Type {i}  ·  {share:.0%} of days", xlim=(0, 24), ylim=(0, centers.max() * 110))
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_facecolor("#f5f7fa")
        ax.grid(axis="y", alpha=.28)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=8, colors="#536174")
        ax.title.set_fontsize(11)
    fig.text(.085, .94, "Eight typical days of household electricity use", fontsize=18,
             fontweight="bold", color="#233248")
    fig.text(.085, .884, "Pre-trial readings  ·  July–December 2012  ·  Sorted by the time of peak use",
             fontsize=10, color="#536174")
    fig.supxlabel("London local hour", fontsize=10, y=.07, color="#536174")
    fig.supylabel("Share of use above the daily minimum (%)", fontsize=10, x=.027, color="#536174")
    fig.savefig(path, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


def run(project, features_path, figure_path):
    started = perf_counter()
    ids, shapes, weekend = load_day_shapes(project)
    with threadpool_limits(limits=2):
        model = fit_dictionary(shapes, np.arange(len(ids)))
        features, counts, centers = encode(model, shapes, weekend, ids)
        features.sort_index().to_parquet(features_path)
        total = sum(table.sum(axis=0) for table in counts.values())
        plot_centers(centers, total / total.sum(), figure_path)
        household_counts, scores = benchmark(project, ids, shapes, weekend)
    return {
        "households": household_counts, "folds": N_FOLDS, "clusters": CLUSTERS,
        "max_fit_days_per_fold": MAX_FIT_DAYS, "minimum_above_daily_minimum_kwh": MIN_KWH,
        "descriptive_dictionary_days": int(total.sum()), "descriptive_dictionary_households": len(ids),
        "household_features": features.columns.tolist(),
        "cluster_profiles": [{"hourly_share": profile.tolist(), "days": int(days)}
                             for profile, days in zip(centers, total)],
        "variants": scores, "elapsed_seconds": perf_counter() - started,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.project, args.features, args.figure), indent=2, allow_nan=False))
