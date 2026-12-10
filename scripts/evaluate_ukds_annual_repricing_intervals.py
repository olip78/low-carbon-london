"""Estimate paired bill differences and intervals for the complete 2013 sample."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_ukds_tariff_did import FLAT_RATE, SEED
from plot_ukds_annual_repricing import reprice

DRAWS = 10000
BATCH = 250


def paired_intervals(rows, rng):
    paired = rows["saving_gbp"].to_numpy()
    values = np.column_stack((paired, 100 * paired / rows["flat_gbp"].to_numpy(), paired > 0))
    simulated = np.empty((DRAWS, values.shape[1]))
    for start in range(0, DRAWS, BATCH):
        count = min(DRAWS - start, BATCH)
        sampled = rng.integers(len(values), size=(count, len(values)))
        simulated[start:start + count] = values[sampled].mean(axis=1)
    intervals = np.quantile(simulated, [.025, .975], axis=0).T
    return {
        label: {"estimate": float(estimate), "ci95": bounds.tolist()}
        for label, estimate, bounds in zip(("saving_gbp_year", "saving_pct_of_flat_cost", "share_saving"),
                                           values.mean(axis=0), intervals)
    }


def evaluate(project):
    frame = reprice(project)
    rng = np.random.default_rng(SEED)
    parts = {}
    for group, rows in frame.groupby("group"):
        np.testing.assert_allclose(rows["flat_gbp"], FLAT_RATE * rows["kwh"])
        parts[group] = {"households": len(rows), **paired_intervals(rows, rng)}
    return {"period": "January–December 2013", "bootstrap_draws": DRAWS, "groups": parts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
