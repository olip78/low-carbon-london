"""Cross-validate cumulative SB response prediction using dynamic-tariff households only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from evaluate_ukds_event_ate import feature_sets
from evaluate_ukds_sb_total_prediction import N_FOLDS, REPEAT_SEEDS, TARGETS, metrics
from evaluate_ukds_xgb_flexibility import fit_xgb


def evaluate(project, prediction_file):
    directory = project / "data" / "processed" / "ukds-7857"
    columns = [f"{kind}_observed_kwh" for kind in TARGETS]
    # Read only actual outcomes; no predictions or models from the pooled fit enter this analysis.
    observed = pd.read_parquet(directory / "sb-total-oof-predictions.parquet", columns=["tariff", *columns])
    observed = observed.loc[observed["tariff"].eq("dynamic"), columns]
    cumulative = json.loads((project / "output" / "eda" / "sb-household-totals.json").read_text())["signals"]
    for kind, col in zip(TARGETS, columns):
        known = cumulative[kind]["groups"]["dynamic"]
        if len(observed) != known["households"]:
            raise ValueError("Unexpected change to the dynamic-tariff sample")
        np.testing.assert_allclose(observed[col].mean(), known["mean_kwh"], atol=1e-10)
    if not observed.index.is_unique or not observed.index.str.startswith("D").all():
        raise ValueError("Unexpected household keys in the treated sample")
    frame, selected = feature_sets(directory, observed)
    x, y = frame[selected["history_and_survey"]], frame[columns].to_numpy()
    predicted = np.empty((len(REPEAT_SEEDS), *y.shape))
    baseline = np.empty_like(predicted)
    for repeat, seed in enumerate(REPEAT_SEEDS):
        splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for train, test in splitter.split(x):
            baseline[repeat, test] = y[train].mean(axis=0)
            for j in range(len(TARGETS)):
                model = fit_xgb(x.iloc[train], y[train, j], ())
                predicted[repeat, test, j] = model.predict(x.iloc[test])

    averaged, averaged_baseline = predicted.mean(axis=0), baseline.mean(axis=0)
    predictions = observed.copy()
    results = {}
    for j, kind in enumerate(TARGETS):
        predictions[f"{kind}_out_of_fold_kwh"] = averaged[:, j]
        predictions[f"{kind}_train_mean_kwh"] = averaged_baseline[:, j]
        repeats = [metrics(y[:, j], pred[:, j], null[:, j]) for pred, null in zip(predicted, baseline)]
        results[kind] = {
            "averaged_out_of_fold": metrics(y[:, j], averaged[:, j], averaged_baseline[:, j]),
            "average_metrics_across_repeats": {key: float(np.mean([run[key] for run in repeats]))
                                               for key in repeats[0]},
            "repeated_cv": repeats,
        }
    predictions.to_parquet(prediction_file)
    return {
        "dynamic_households": len(frame), "events": {kind: cumulative[kind]["events"] for kind in TARGETS},
        "features": x.columns.tolist(), "folds_per_repeat": N_FOLDS, "repeat_seeds": REPEAT_SEEDS, "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project, args.predictions), indent=2, allow_nan=False))
