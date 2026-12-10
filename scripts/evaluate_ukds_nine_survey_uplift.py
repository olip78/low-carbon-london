"""Validate rankings of SB and CM treatment response on held-out households."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from evaluate_ukds_event_ate import (
    BOOTSTRAPS, END, HALF_HOUR, N_FOLDS, POOLED, PROPENSITY_FLOOR, SEED, START,
    estimating_terms, feature_sets, interval, match, measure, outcomes, read_calendar,
)
from evaluate_ukds_event_ate_benchmark import propensity_diagnostics
from evaluate_ukds_nine_survey_answers import CATEGORICAL, core_answers


DIRECTION = np.array([-1, 1, -1, -1])


def prepare(x):
    categories = [col for col in x if col in CATEGORICAL or not pd.api.types.is_numeric_dtype(x[col])]
    numbers = [col for col in x if col not in categories]
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), numbers),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categories),
    ])


def nuisance(x, y, d, query):
    transform = prepare(x)
    training, test = transform.fit_transform(x), transform.transform(query)
    e = LogisticRegression(C=1., max_iter=1000).fit(training, d).predict_proba(test)[:, 1]
    m0, m1 = (Ridge(alpha=10).fit(training[group], y[group]).predict(test) for group in (~d, d))
    return m0, m1, e


def dr_scores(y, d, fit):
    contrast, residual, _, _ = estimating_terms(y, d, *fit, PROPENSITY_FLOOR)
    return contrast + residual


def learn(x, y, d, evaluation):
    pseudo = np.empty_like(y)
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for training, validation in folds.split(x, d):
        fit = nuisance(x.iloc[training], y[training], d[training], x.iloc[validation])
        pseudo[validation] = dr_scores(y[validation], d[validation], fit)
    transform = prepare(x)
    train_features, test_features = transform.fit_transform(x), transform.transform(evaluation)
    return np.column_stack([
        XGBRegressor(n_estimators=120, max_depth=2, learning_rate=.04,
                     reg_lambda=12, min_child_weight=12, n_jobs=2, random_state=SEED)
        .fit(train_features, pseudo[:, j]).predict(test_features)
        for j in range(y.shape[1])
    ])


def validate(score, ranks, treated):
    # The validation scores use a common adjustment model for both rankings.
    rng = np.random.default_rng(SEED)
    result = {}
    weights = rng.multinomial(len(score), np.full(len(score), 1 / len(score)), size=BOOTSTRAPS)
    for j, key in enumerate(POOLED):
        results, point_gaps, boot_gaps = {}, [], []
        for label, prediction in ranks.items():
            ordered = np.argsort(prediction[:, j] * DIRECTION[j], kind="stable")
            quartiles = np.array_split(ordered, 4)
            points = [score[group, j].mean() for group in quartiles]
            draws = []
            for group in quartiles:
                subset = weights[:, group]
                draws.append((subset @ score[group, j]) / subset.sum(axis=1))
            sign = DIRECTION[j]
            gap = sign * (points[-1] - points[0])
            gap_draws = sign * (draws[-1] - draws[0])
            point_gaps.append(gap)
            boot_gaps.append(gap_draws)
            results[label] = {
                "quartiles_weakest_to_strongest": [
                    {"households": int(len(group)), "dynamic": int(treated[group].sum()),
                     **interval(point, resamples)}
                    for group, point, resamples in zip(quartiles, points, draws)
                ],
                "strongest_minus_weakest_in_expected_direction": interval(gap, gap_draws),
            }
        result[key] = {"rankings": results,
                       "incremental_separation_from_survey": interval(point_gaps[1] - point_gaps[0],
                                                                    boot_gaps[1] - boot_gaps[0])}
    return result


def gain_curves(scores, ranks):
    n = len(scores)
    counts = np.r_[0, np.rint(n * np.arange(.05, 1, .05)).astype(int), n]
    fractions = counts / n
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
    output = {}
    for j, key in enumerate(POOLED):
        signed = scores[:, j] * DIRECTION[j]
        overall = signed.mean()
        trial_means = weights @ signed / n
        curves, areas, resampled_areas = {}, [], []
        for label, predicted in ranks.items():
            ordered = np.argsort(predicted[:, j] * DIRECTION[j], kind="stable")[::-1]
            point = [0.]
            draws = [np.zeros(BOOTSTRAPS)]
            for count, fraction in zip(counts[1:-1], fractions[1:-1]):
                selected = ordered[:count]
                observed = signed[selected]
                subset = weights[:, selected]
                sampled = (subset @ observed) / subset.sum(axis=1)
                point.append(float(fraction * (observed.mean() - overall)))
                draws.append(fraction * (sampled - trial_means))
            point.append(0.)
            draws.append(np.zeros(BOOTSTRAPS))
            area = trapezoid(point, fractions)
            resampled = trapezoid(np.stack(draws, axis=1), fractions, axis=1)
            areas.append(area)
            resampled_areas.append(resampled)
            curves[label] = {
                "fraction_targeted": fractions.tolist(),
                "gain_above_random": [interval(p, b) for p, b in zip(point, draws)],
                "area_above_random": interval(area, resampled),
            }
        output[key] = {"curves": curves, "area_change_with_nine_answers": interval(
            areas[1] - areas[0], resampled_areas[1] - resampled_areas[0]
        )}
    return output


def plot_curves(summary, filename, panel_titles=None):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    splits = [summary, *summary["sensitivity_splits"]]
    colors = {"history": "#397487", "history_and_nine_answers": "#a65a42"}
    fig, axes = plt.subplots(1, len(splits), sharex=True, sharey=True,
                             figsize=(12.2, 4.65), facecolor="#f5f7fa")
    fig.subplots_adjust(left=.095, right=.97, top=.71, bottom=.23, wspace=.16)
    ink, muted = "#233248", "#536174"
    titles = panel_titles or [f"Validation split {i}" for i in range(1, len(splits) + 1)]
    for ax, split, title in zip(axes, splits, titles, strict=True):
        curves = split["gain_curves"]["cm_share_pp"]["curves"]
        for model, row in curves.items():
            fraction = np.asarray(row["fraction_targeted"]) * 100
            gain = row["gain_above_random"]
            if model == "history_and_nine_answers":
                low, high = np.array([item["ci95"] for item in gain]).T
                ax.fill_between(fraction, low, high, color=colors[model], alpha=.13, linewidth=0)
            ax.plot(fraction, [item["estimate"] for item in gain], color=colors[model], lw=1.8)
        ax.axhline(0, color="#75839a", ls="--", lw=1)
        ax.axvline(25, color="#b4bdc9", ls=":", lw=.9)
        ax.set(title=title, xlim=(0, 100), xticks=[0, 25, 50, 75, 100])
        ax.set_facecolor("#f5f7fa")
        ax.tick_params(length=0, labelsize=9, colors=muted)
        ax.grid(axis="y", alpha=.28)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Gain over random targeting (pp)", fontsize=10, color=muted)
    fig.supxlabel("Share of households selected by predicted uplift (%)", y=.122, fontsize=10, color=muted)
    fig.text(.095, .94, "Can we rank households by response to CM signals?",
             fontsize=18, fontweight="bold", color=ink)
    fig.text(.095, .877, "High-price consumption share  ·  Held-out households only",
             fontsize=10, color=muted)
    handles = [Line2D([], [], color=colors[name], lw=2) for name in colors]
    handles.append(Line2D([], [], color="#75839a", ls="--", lw=1))
    fig.legend(handles, ["History only", "History + nine survey answers", "Random selection"],
               loc="upper left", bbox_to_anchor=(.088, .853), ncol=3, frameon=False, fontsize=9)
    fig.text(.095, .05, "Shading shows pointwise 95% household bootstrap intervals for history + survey. "
                        "Models and event dates are held fixed.", fontsize=8.5, color=muted)
    fig.savefig(filename, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


def evaluate_split(designs, y, treated, seed):
    training, test = train_test_split(np.arange(len(y)), test_size=.5, stratify=treated, random_state=seed)
    ranks = {name: learn(x.iloc[training], y[training], treated[training], x.iloc[test])
             for name, x in designs.items()}
    full = designs["history_and_nine_answers"]
    fit = nuisance(full.iloc[training], y[training], treated[training], full.iloc[test])
    tested = dr_scores(y[test], treated[test], fit)
    return {
        "train_households": len(training), "test_households": len(test),
        "test_dynamic_households": int(treated[test].sum()), "bootstrap_draws": BOOTSTRAPS, "seed": seed,
        "test_propensity_diagnostics": propensity_diagnostics(fit[2], treated[test]),
        "outcomes": validate(tested, ranks, treated[test]),
        "gain_curves": gain_curves(tested, ranks),
    }


def load_sample(project):
    output = project / "output" / "eda"
    directory = project / "data" / "processed" / "ukds-7857"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "nine-survey-analysis.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(directory, outcomes(readings, events).dropna())
    survey = core_answers(directory).reindex(frame.index)
    complete = survey.notna().all(axis=1)
    frame, survey = frame.loc[complete], survey.loc[complete]
    treated = frame.index.str.startswith("D")
    if {"dynamic": int(treated.sum()), "control": int((~treated).sum())} != reference["complete_survey_households"]:
        raise ValueError("Unexpected change to the sample with nine survey responses")
    y = frame[list(POOLED)].to_numpy()
    history = frame[selected["history"]]
    designs = {"history": history, "history_and_nine_answers": history.join(survey)}
    return designs, y, treated


def evaluate(project):
    designs, y, treated = load_sample(project)
    main = evaluate_split(designs, y, treated, SEED)
    main["sensitivity_splits"] = [evaluate_split(designs, y, treated, seed) for seed in (SEED + 1, SEED + 2)]
    return main



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    result = evaluate(args.project)
    if args.figure:
        plot_curves(result, args.figure)
    print(json.dumps(result, indent=2, allow_nan=False))
