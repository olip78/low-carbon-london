"""Estimate 2013 high-price consumption-share uplift with a two-model XGBoost learner."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from build_ukds_daily_features import HALF_HOUR, interpolate_short_gaps, load_window
from evaluate_ukds_profile_retrieval import select_variants
from evaluate_ukds_tariff_did import N_FOLDS, SEED
from evaluate_ukds_xgb_flexibility import fit_xgb

START = pd.Timestamp("2013-01-01")
MID = pd.Timestamp("2013-07-01")
END = pd.Timestamp("2014-01-01")
PAD = 3 * HALF_HOUR


def annual_readings(project):
    prices = pd.read_csv(project / "data/processed/ukds-7857/tariff_intervals.csv", parse_dates=["gmt_end"])
    high = pd.DatetimeIndex(prices.loc[prices["Price"].eq(.672), "gmt_end"])
    high = high[(high > START) & (high <= END)]
    if not high.is_unique:
        raise ValueError("Duplicate high-price slots")
    groups = []
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group in ("n", "d"):
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group}.csv")]
            halves = []
            for start, end in ((START, MID), (MID, END)):
                # The overlap keeps interpolation consistent at the internal seam.
                dates = pd.date_range(max(START, start - PAD) + HALF_HOUR, min(END, end + PAD), freq=HALF_HOUR)
                ids, readings = load_window(archive, member, dates)
                interpolate_short_gaps(readings)
                use = (dates > start) & (dates <= end)
                halves.append(pd.DataFrame({
                    "annual": readings[use].sum(axis=0),
                    "high": readings[use & dates.isin(high)].sum(axis=0),
                }, index=pd.Index(ids, name="Household_id")))
                del readings
            combined = halves[0].add(halves[1]).assign(group=group.upper())
            groups.append(combined)
    return pd.concat(groups, verify_integrity=True).sort_index(), len(high)


def metrics(y, prediction, baseline):
    return {
        label: {"rmse_pp": float(np.sqrt(np.mean((y - values)**2))),
                "mae_pp": float(np.mean(abs(y - values)))}
        for label, values in (("xgboost", prediction), ("constant", baseline))
    }


def uplift(frame, features):
    d = frame["group"].eq("D").to_numpy()
    y = frame["share_pp"].to_numpy()
    x = frame[features].astype(float)
    predicted = np.empty((len(x), 2))
    baseline = np.empty(len(x))
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(x, d):
        for j in (0, 1):
            train = training[d[training] == j]
            test = validation[d[validation] == j]
            model = fit_xgb(x.iloc[train], y[train], ())
            predicted[validation, j] = np.clip(model.predict(x.iloc[validation]), 0, 100)
            baseline[test] = y[train].mean()
    tau = predicted[:, 1] - predicted[:, 0]
    return {
        "ate_pp": float(tau.mean()),
        "att_pp": float(tau[d].mean()),
        "atu_pp": float(tau[~d].mean()),
        "predicted_uplift_percentiles_pp": dict(zip(
            ("p10", "p50", "p90"), np.quantile(tau, [.1, .5, .9]).tolist()
        )),
        "factual_prediction": {
            name: metrics(y[mask], predicted[mask, j], baseline[mask])
            for name, mask, j in (("control", ~d, 0), ("dynamic", d, 1))
        },
    }


def annual_sample(project):
    annual, high_slots = annual_readings(project)
    history_dir = project / "data/processed/ukds-7857"
    daily = pd.read_csv(history_dir / "baseline_daily_features.csv", index_col="Household_id")
    weekly = pd.read_parquet(history_dir / "baseline_weekly_flexibility.parquet")
    if set(annual.index) != set(daily.index) or set(annual.index) != set(weekly.index):
        raise ValueError("Unexpected household keys")
    volumes = select_variants(daily)["volume_and_shape"]
    flex = weekly.columns[~weekly.columns.str.endswith("_valid_weeks")].tolist()
    features = volumes + flex
    complete = annual.dropna(subset=["annual", "high"])
    valid = complete.loc[complete["annual"].gt(0)].copy()
    valid["share_pp"] = 100 * valid["high"] / valid["annual"]
    if not valid["share_pp"].between(0, 100).all():
        raise ValueError("Invalid high-price share")
    valid = valid.join(daily[volumes], validate="one_to_one").join(weekly[flex], validate="one_to_one")
    mean_shares = valid.groupby("group")["share_pp"].mean()
    return valid, features, {
        "outcome": "Household kWh in the common 2013 high-price calendar divided by household annual kWh",
        "high_slots": high_slots,
        "households": {
            name: {"source": int(rows["all"]), "full_year": int(rows["full"]), "positive_total": int(rows["positive"])}
            for name, rows in pd.DataFrame({
                "all": annual.groupby("group").size(), "full": complete.groupby("group").size(),
                "positive": valid.groupby("group").size(),
            }).iterrows()
        },
        "observed_group_shares_pct": mean_shares.to_dict(),
        "unadjusted_difference_pp": float(mean_shares["D"] - mean_shares["N"]),
        "feature_period": "July–December 2012",
        "features": features,
        "cross_fit_folds": N_FOLDS,
        "seed": SEED,
    }


def evaluate(project):
    sample, features, metadata = annual_sample(project)
    return {**metadata, "xgboost_t_learner": uplift(sample, features)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
