"""Estimate household electricity savings in the Low Carbon London two-period panel."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from build_ukds_daily_features import END, HALF_HOUR, START, interpolate_short_gaps, load_window
from evaluate_ukds_cost_forecast import CATEGORICAL_SURVEY, FLAT_RATE, NUMERIC_SURVEY, POST_MONTHS
from evaluate_ukds_profile_retrieval import select_variants


PRE_MONTHS = tuple(month.replace("2013", "2012") for month in POST_MONTHS)
MONTH_DAYS = pd.Series(pd.PeriodIndex(PRE_MONTHS, freq="M").days_in_month, index=PRE_MONTHS)
HALFYEAR_DAYS = int(MONTH_DAYS.sum())
N_FOLDS = 5
SEED = 42


def load_pre(project):
    starts = pd.date_range(START, END, freq=HALF_HOUR, inclusive="left")
    gmt_end = starts + HALF_HOUR
    month_key = starts.strftime("%Y-%m")
    frames = []
    with ZipFile(project / "data/raw/UKDA-7857-csv.zip") as archive:
        for group in ("d", "n"):
            member, = [name for name in archive.namelist() if name.endswith(f"/consumption_{group}.csv")]
            ids, readings = load_window(archive, member, gmt_end)
            raw_complete = np.isfinite(readings).all(axis=0)
            interpolate_short_gaps(readings)
            data = {
                month: readings[month_key == month].sum(axis=0) * FLAT_RATE / MONTH_DAYS[month]
                for month in PRE_MONTHS
            }
            data["pre_raw_complete"] = raw_complete
            frames.append(pd.DataFrame(data, index=pd.Index(ids, name="Household_id")))
    return pd.concat(frames, verify_integrity=True).sort_index()


def build_panel(project):
    directory = project / "data/processed/ukds-7857"
    columns = ["Household_id", "group", *CATEGORICAL_SURVEY, *NUMERIC_SURVEY]
    homes = pd.read_csv(directory / "households.csv", usecols=columns, index_col="Household_id").sort_index()
    profiles = pd.read_csv(directory / "baseline_daily_features.csv", index_col="Household_id").sort_index()
    months = pd.read_parquet(directory / "household_month.parquet")
    months = months.loc[months["month"].isin(POST_MONTHS)]
    expected = months["month"].map(dict(zip(POST_MONTHS, MONTH_DAYS))) * 48
    if not months["expected_slots"].eq(expected).all():
        raise ValueError("Unexpected post-treatment month lengths")
    post_cost = months.reset_index().pivot(index="Household_id", columns="month", values="cost_gbp_complete")
    post = post_cost.loc[:, list(POST_MONTHS)].div(MONTH_DAYS.to_numpy(), axis="columns").sort_index()
    pre = load_pre(project)
    if not all(homes.index.equals(index) for index in (profiles.index, pre.index, post.index)):
        raise ValueError("Household IDs do not agree across input files")
    if not homes["group"].isin(["D", "N"]).all():
        raise ValueError("Unrecognized tariff group")
    frame = homes.join(profiles).join(pre).join(post)
    frame["pre"] = frame[list(PRE_MONTHS)].mul(MONTH_DAYS).sum(axis=1, min_count=6) / HALFYEAR_DAYS
    frame["post"] = frame[list(POST_MONTHS)].mul(MONTH_DAYS.to_numpy()).sum(axis=1, min_count=6) / HALFYEAR_DAYS
    frame["change"] = frame["post"] - frame["pre"]
    coverage = {}
    for group, rows in frame.groupby("group"):
        coverage[group] = {
            "all": int(len(rows)),
            "pre_complete": int(rows["pre"].notna().sum()),
            "post_complete": int(rows["post"].notna().sum()),
            "both_complete": int(rows["change"].notna().sum()),
            "both_complete_with_raw_pre": int((rows["change"].notna() & rows["pre_raw_complete"]).sum()),
        }
    return frame.dropna(subset=["change"]).copy(), coverage


def estimate(estimate_value, se):
    return {
        "estimate_gbp_day": float(estimate_value),
        "se_gbp_day": float(se),
        "ci95_gbp_day": [float(estimate_value - 1.96 * se), float(estimate_value + 1.96 * se)],
    }


def difference(control, dynamic):
    control, dynamic = np.asarray(control), np.asarray(dynamic)
    se = np.sqrt(control.var(ddof=1) / len(control) + dynamic.var(ddof=1) / len(dynamic))
    return estimate(control.mean() - dynamic.mean(), se)


def simple_did(panel):
    control = panel.loc[panel["group"].eq("N")]
    dynamic = panel.loc[panel["group"].eq("D")]
    c0, c1 = control[["pre", "post"]].mean()
    d0, d1 = dynamic[["pre", "post"]].mean()
    ratio = c1 / c0
    proportional_post = d0 * ratio
    gradient_control = np.array([-d0 * c1 / c0**2, d0 / c0])
    gradient_dynamic = np.array([ratio, -1.0])
    variance = sum(
        grad @ group[["pre", "post"]].cov().to_numpy() @ grad / len(group)
        for grad, group in ((gradient_control, control), (gradient_dynamic, dynamic))
    )
    return {
        "unadjusted_did": difference(control["change"], dynamic["change"]),
        "proportional_growth": estimate(proportional_post - d1, np.sqrt(variance)),
        "groups": {
            name: {
                "households": int(len(rows)),
                "pre_gbp_day": float(rows["pre"].mean()),
                "post_gbp_day": float(rows["post"].mean()),
                "change_gbp_day": float(rows["change"].mean()),
                "growth_percent": float(100 * (rows["post"].mean() / rows["pre"].mean() - 1)),
            }
            for name, rows in (("N", control), ("D", dynamic))
        },
        "growth_difference_d_minus_n_percentage_points": float(100 * (d1 / d0 - ratio)),
        "control_growth_counterfactual_d_post_gbp_day": float(proportional_post),
    }


def preparation(columns):
    categories = [col for col in columns if col in CATEGORICAL_SURVEY]
    continuous = [col for col in columns if col not in categories]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
         continuous),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="__missing__"),
            OneHotEncoder(handle_unknown="ignore"),
         ), categories),
    ])


def fit_nuisances(panel, columns, treated, delta, folds):
    features = panel.loc[:, columns].copy()
    for col in CATEGORICAL_SURVEY:
        if col in columns:
            features[col] = features[col].astype(object).fillna(np.nan)
    e, trend = np.empty(len(panel)), np.empty_like(delta, dtype=float)
    for train, test in folds:
        controls = train[~treated[train]]
        propensity = make_pipeline(preparation(columns), LogisticRegression(C=1.0, max_iter=1000))
        outcome = make_pipeline(preparation(columns), Ridge(alpha=10.0))
        propensity.fit(features.iloc[train], treated[train])
        outcome.fit(features.iloc[controls], delta[controls])
        e[test] = propensity.predict_proba(features.iloc[test])[:, 1]
        trend[test] = outcome.predict(features.iloc[test])
    return e, trend


def dr_att(treated, delta, e, trend):
    controls = ~treated
    odds = e[controls] / (1 - e[controls])
    # Normalize comparison weights to sum to one, as in the panel DR-DiD estimator.
    weights = odds / odds.sum()
    residual = delta - trend
    treated_mean = residual[treated].mean()
    control_mean = weights @ residual[controls]
    att = treated_mean - control_mean

    # Influence function for the two normalized means, using out-of-fold nuisances.
    influence = np.zeros(len(delta))
    influence[treated] = (residual[treated] - treated_mean) / treated.mean()
    influence[controls] = -len(delta) * weights * (residual[controls] - control_mean)
    se = influence.std(ddof=1) / np.sqrt(len(delta))
    return {
        "att": float(att),
        "se": float(se),
        "outcome_regression_att": float(treated_mean),
        "overlap": {
            "quantiles": [0.01, 0.05, 0.5, 0.95, 0.99],
            "propensity_dynamic": np.quantile(e[treated], [0.01, 0.05, 0.5, 0.95, 0.99]).tolist(),
            "propensity_control": np.quantile(e[controls], [0.01, 0.05, 0.5, 0.95, 0.99]).tolist(),
            "control_effective_households": float(1 / (weights @ weights)),
            "max_control_weight": float(weights.max()),
            "dynamic_outside_control_score_range": int(
                ((e[treated] < e[controls].min()) | (e[treated] > e[controls].max())).sum()
            ),
        },
    }


def dr_did(treated, delta, e, trend):
    result = dr_att(treated, delta, e, trend)
    return {
        **estimate(-result["att"], result["se"]),
        "outcome_regression_gbp_day": -result["outcome_regression_att"],
        "overlap": result["overlap"],
    }


def adjusted(panel):
    treatments = panel["group"].eq("D").to_numpy()
    delta = panel["change"].to_numpy()
    folds = list(StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(panel, treatments))
    features = select_variants(panel)
    survey = list(CATEGORICAL_SURVEY + NUMERIC_SURVEY)
    variants = {
        "volume": features["volume"],
        "volume_survey": features["volume"] + survey,
        "volume_survey_shape": features["volume_and_shape"] + survey,
    }
    return {
        name: {"features": columns, **dr_did(treatments, delta, *fit_nuisances(panel, columns, treatments, delta, folds))}
        for name, columns in variants.items()
    }


def pretrends(panel):
    treated = panel["group"].eq("D")
    first = PRE_MONTHS[0]
    return {
        month: {
            "dynamic_gbp_day": float(panel.loc[treated, month].mean()),
            "control_gbp_day": float(panel.loc[~treated, month].mean()),
            "saving_relative_to_july": difference(
                panel.loc[~treated, month] - panel.loc[~treated, first],
                panel.loc[treated, month] - panel.loc[treated, first],
            ),
        }
        for month in PRE_MONTHS
    }


def plot_pretrends(data, path):
    import matplotlib.pyplot as plt

    labels = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    y = [row["saving_relative_to_july"]["estimate_gbp_day"] * 100 for row in data.values()]
    low, high = zip(*[
        [bound * 100 for bound in row["saving_relative_to_july"]["ci95_gbp_day"]]
        for row in data.values()
    ])
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7), layout="constrained")
    axes[0].plot(labels, [row["dynamic_gbp_day"] for row in data.values()], "o-", color="#9b3b38",
                 label="Future dynamic tariff group")
    axes[0].plot(labels, [row["control_gbp_day"] for row in data.values()], "o-", color="#285d78",
                 label="Flat tariff group")
    axes[0].set(title="Pre-trial electricity costs", ylabel="£ per household per day")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].axhline(0, color="#808080", linewidth=1)
    axes[1].fill_between(labels, low, high, color="#285d78", alpha=0.16, label="95% interval")
    axes[1].plot(labels, y, "o-", color="#285d78")
    axes[1].set(title="Placebo DiD relative to July", ylabel="pence per household per day")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Low Carbon London · July–December 2012", fontweight="bold")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--plot", type=Path, help="Write the pre-treatment plot")
    args = parser.parse_args()
    panel, coverage = build_panel(args.project)
    prior = pretrends(panel)
    if args.plot:
        plot_pretrends(prior, args.plot)
    survey = panel.loc[:, list(CATEGORICAL_SURVEY + NUMERIC_SURVEY)].notna().any(axis=1)
    result = {
        "pre": list(PRE_MONTHS),
        "post": list(POST_MONTHS),
        "days_per_window": HALFYEAR_DAYS,
        "flat_rate_gbp_kwh": FLAT_RATE,
        "coverage": coverage,
        "survey_available": {group: int(survey[panel["group"].eq(group)].sum()) for group in ("D", "N")},
        "simple": simple_did(panel),
        "adjusted_dr_did": adjusted(panel),
        "raw_pre_completeness_sensitivity": simple_did(panel.loc[panel["pre_raw_complete"]]),
        "pre_trends": prior,
        "adjustment_folds": N_FOLDS,
        "adjustment_seed": SEED,
    }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

