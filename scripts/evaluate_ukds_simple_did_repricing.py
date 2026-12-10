"""Reconcile the ordinary DiD with same-profile tariff repricing."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_tariff_did import HALFYEAR_DAYS, POST_MONTHS, build_panel, difference, estimate, simple_did


def evaluate(project):
    panel, coverage = build_panel(project)
    dynamic = panel.loc[panel["group"].eq("D")]
    control = panel.loc[panel["group"].eq("N")]
    monthly = pd.read_parquet(project / "data/processed/ukds-7857/household_month.parquet")
    monthly = monthly.loc[monthly["group"].eq("D") & monthly["month"].isin(POST_MONTHS)]
    flat = monthly.reset_index().pivot(
        index="Household_id", columns="month", values="flat_cost_same_profile_gbp_complete"
    )
    repriced = flat.loc[dynamic.index, list(POST_MONTHS)].sum(axis=1, min_count=len(POST_MONTHS)) / HALFYEAR_DAYS
    if repriced.isna().any():
        raise ValueError("Missing complete repriced outcome on the DiD panel")
    price_savings = repriced - dynamic["post"]
    price = estimate(price_savings.mean(), price_savings.sem())
    volume = difference(control["change"], repriced - dynamic["pre"])
    simple = simple_did(panel)
    total = simple["unadjusted_did"]["estimate_gbp_day"]
    np.testing.assert_allclose(total, price["estimate_gbp_day"] + volume["estimate_gbp_day"], atol=1e-12)
    return {
        "days": HALFYEAR_DAYS,
        "coverage": coverage,
        "simple": simple,
        "dynamic_flat_same_profile_gbp_day": float(repriced.mean()),
        "dynamic_counterfactual_flat_did_gbp_day": float(dynamic["post"].mean() + total),
        "price_component": price,
        "volume_component": volume,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.project), indent=2, allow_nan=False))
