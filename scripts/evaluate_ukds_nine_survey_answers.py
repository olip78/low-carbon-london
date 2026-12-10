"""Re-estimate event responses and treated-only SB prediction for complete core surveys."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, N_FOLDS, POOLED, SEED, START, feature_sets, interval, match, measure, outcomes, read_calendar
from evaluate_ukds_sb_total_prediction import REPEAT_SEEDS, TARGETS, metrics
from evaluate_ukds_xgb_flexibility import fit_xgb


NONANSWER = r"(?i)^(?:don['’]?t know|do not know|not known|no reply|not answered|not stated|refused|prefer not to (?:say|answer)|not applicable|n/a|unknown|none stated|nan|-)?$"
SIMPLE = {"decision_maker": "Q212", "household_size": "Q213", "work_from_home": "Q234",
          "rooms": "Q238", "bedrooms": "Q239", "central_heating": "Q246", "water_heating": "Q248"}
AGE = [f"Q{i}" for i in range(222, 230)]
DWELLING = {"Q235": "house", "Q236": "flat", "Q237": "mobile"}
CATEGORICAL = ("decision_maker", "first_known_age_band", "work_from_home", "dwelling_type",
               "central_heating", "water_heating")


def core_answers(directory):
    raw = pd.read_parquet(directory / "survey_answers_by_code.parquet",
                          columns=[*SIMPLE.values(), *AGE, *DWELLING])
    cleaned = raw.astype("string").apply(lambda col: col.str.strip())
    cleaned = cleaned.mask(cleaned.apply(lambda col: col.str.fullmatch(NONANSWER, na=False)))
    answers = pd.DataFrame({label: cleaned[code] for label, code in SIMPLE.items()})
    answers["first_known_age_band"] = cleaned[AGE].bfill(axis=1).iloc[:, 0]
    dwelling = cleaned[list(DWELLING)].notna()
    answers["dwelling_type"] = pd.Series(np.select(
        [dwelling.sum(axis=1).gt(1), *(dwelling[c] for c in DWELLING)],
        ["multiple", *DWELLING.values()], default="none"), index=raw.index
    ).replace("none", np.nan)
    for name in ("household_size", "rooms", "bedrooms"):
        answers[name] = pd.to_numeric(answers[name], errors="raise").astype(float)
    for name in CATEGORICAL:
        answers[name] = answers[name].astype(object)
        answers[name] = answers[name].where(answers[name].notna(), np.nan)
    return answers


def group_contrast(y, treated, complete):
    arms = [y[mask & (complete == answered)] for mask in (~treated, treated) for answered in (False, True)]
    counts = np.array([len(rows) for rows in arms])
    group = counts.reshape(2, 2)
    def estimates(means):
        means = means.reshape(2, 2, -1)
        full = (means * group[..., None]).sum(axis=1) / group.sum(axis=1, keepdims=True)
        return means[1, 1] - means[0, 1], full[1] - full[0]

    point = estimates(np.array([arm.mean(axis=0) for arm in arms]))
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, 2, y.shape[1]))
    for i in range(BOOTSTRAPS):
        draws[i] = estimates(np.array([arm[rng.integers(len(arm), size=len(arm))].mean(axis=0) for arm in arms]))
    return {
        label: {"complete_nine": interval(point[0][j], draws[:, 0, j]),
                "full_sample": interval(point[1][j], draws[:, 1, j]),
                "complete_nine_minus_full": interval(point[0][j] - point[1][j], draws[:, 0, j] - draws[:, 1, j])}
        for j, label in enumerate(POOLED)
    }


def fit_nine(train, y):
    categorical = [col for col in train if col in CATEGORICAL]
    numeric = [col for col in train if col not in categorical]
    # The same boosting settings as the previous SB benchmark.
    transform = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return make_pipeline(transform, XGBRegressor(
        n_estimators=180, max_depth=3, learning_rate=.04, reg_lambda=8,
        random_state=SEED, n_jobs=2,
    )).fit(train, y)


def evaluate_predictions(frame, features, survey, event_counts):
    y = frame[list(TARGETS.values())].to_numpy() * list(event_counts.values())
    x = {
        "history": frame[features["history"]],
        "history_and_previous_survey": frame[features["history_and_survey"]],
        "history_and_nine_answers": frame[features["history"]].join(survey),
    }
    predicted = {name: np.empty((len(REPEAT_SEEDS), *y.shape)) for name in x}
    baseline = np.empty((len(REPEAT_SEEDS), *y.shape))
    for repeat, seed in enumerate(REPEAT_SEEDS):
        splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for train, test in splitter.split(frame):
            baseline[repeat, test] = y[train].mean(axis=0)
            for name, table in x.items():
                for j in range(len(TARGETS)):
                    if name == "history_and_nine_answers":
                        model = fit_nine(table.iloc[train], y[train, j])
                    else:
                        model = fit_xgb(table.iloc[train], y[train, j], ())
                    predicted[name][repeat, test, j] = model.predict(table.iloc[test])
    answer = {}
    for j, kind in enumerate(TARGETS):
        answer[kind] = {}
        for name, model in predicted.items():
            runs = [metrics(y[:, j], values[:, j], null[:, j]) for values, null in zip(model, baseline)]
            answer[kind][name] = {
                "average_metrics_across_repeats": {key: float(np.mean([m[key] for m in runs])) for key in runs[0]},
                "averaged_out_of_fold": metrics(y[:, j], model.mean(axis=0)[:, j], baseline.mean(axis=0)[:, j]),
                "repeated_cv": runs,
            }
    return answer


def evaluate(project):
    output = project / "output" / "eda"
    directory = project / "data" / "processed" / "ukds-7857"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "event-ate-benchmark.json").read_text())
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("Unexpected change to the event calendar")
    readings = measure(project, dates, events)
    frame, selected = feature_sets(directory, outcomes(readings, events).dropna())
    treated = frame.index.str.startswith("D")
    survey = core_answers(directory).reindex(frame.index)
    complete = survey.notna().all(axis=1).to_numpy()
    counts = {"dynamic": int((complete & treated).sum()), "control": int((complete & ~treated).sum())}
    if counts != {"dynamic": 575, "control": 1034}:
        raise ValueError(f"Unexpected change to the previously counted complete surveys: {counts}")
    contrasts = group_contrast(frame[list(POOLED)].to_numpy(), treated, complete)
    for label, result in contrasts.items():
        np.testing.assert_allclose(result["full_sample"]["estimate"],
                                   reference["outcomes"][label]["unadjusted"]["estimate"], atol=1e-10)
    event_counts = {kind: sum(meta["kind"] == kind for meta, _, _ in events) for kind in TARGETS}
    prediction = evaluate_predictions(frame.loc[complete & treated], selected,
                                      survey.loc[complete & treated], event_counts)
    return {"complete_survey_households": counts, "nine_questions": survey.columns.tolist(),
            "observed_group_contrasts": contrasts, "prediction_events": event_counts,
            "folds_per_repeat": N_FOLDS, "repeat_seeds": REPEAT_SEEDS,
            "treated_prediction": prediction, "bootstrap_draws": BOOTSTRAPS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
