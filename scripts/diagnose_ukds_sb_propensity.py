"""Reproduce the SB uplift propensity scores and visualise overlap and calibration."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from evaluate_ukds_ate_report import household_features
from evaluate_ukds_event_ate import END, HALF_HOUR, PROPENSITY_FLOOR, SEED, START
from evaluate_ukds_event_tlearner import match, measure, outcomes, read_calendar
from evaluate_ukds_nine_survey_uplift import nuisance
from evaluate_ukds_sb_uplift import OUTCOMES, OUTER_FOLDS


def estimate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    events, excluded = match(read_calendar(project), dates)
    output = project / "output" / "eda"
    prior = json.loads((output / "event-tlearner.json").read_text())
    reference = json.loads((output / "sb-uplift-overlap.json").read_text())
    if [meta for meta, _, _ in events] != prior["used_events"] or excluded != prior["excluded_events"]:
        raise ValueError("The events differ from the uplift analysis")
    frame, history, _, _, _, _ = household_features(project, outcomes(measure(project, dates, events), events))
    x = frame[history]
    y = frame[list(OUTCOMES)].to_numpy()
    treated = frame.index.str.startswith("D")
    counts = {"dynamic": int(treated.sum()), "flat": int((~treated).sum())}
    if counts != reference["households"]:
        raise ValueError("The household sample differs from the uplift analysis")

    propensity = np.full(len(frame), np.nan)
    fold_ids = np.zeros(len(frame), dtype=int)
    baseline = np.empty(len(frame))
    folds = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED)
    for fold_id, (train, test) in enumerate(folds.split(x, treated), start=1):
        _, _, propensity[test] = nuisance(x.iloc[train], y[train], treated[train], x.iloc[test])
        fold_ids[test] = fold_id
        baseline[test] = treated[train].mean()
    auc = roc_auc_score(treated, propensity)
    np.testing.assert_allclose(auc, reference["propensity"]["propensity_roc_auc_oof"], atol=1e-12)
    np.testing.assert_allclose([propensity.min(), propensity.max()], reference["propensity_min_max"], atol=1e-12)
    clipped = np.clip(propensity, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    weights = np.where(treated, 1 / clipped, 1 / (1 - clipped))

    bins = np.array_split(np.argsort(propensity, kind="stable"), 10)
    calibration = [{"households": len(group), "predicted": float(propensity[group].mean()),
                    "observed": float(treated[group].mean())} for group in bins]
    diagnostics = {
        label: {"households": int(mask.sum()), "propensity_p05_p50_p95": np.quantile(propensity[mask], [.05, .5, .95]).tolist(),
                "clipped": int(np.count_nonzero(propensity[mask] != clipped[mask]))}
        for label, mask in (("dynamic", treated), ("flat", ~treated))
    }
    records = [{"household_id": household, "tariff": "dynamic" if arm else "flat",
                "fold": int(fold), "propensity": float(p), "propensity_for_weights": float(pc),
                "weight": float(weight)}
               for household, arm, fold, p, pc, weight in zip(
                   frame.index, treated, fold_ids, propensity, clipped, weights, strict=True)]
    return {"auc": float(auc), "dynamic_share": float(treated.mean()),
            "brier": float(brier_score_loss(treated, propensity)),
            "brier_training_share_baseline": float(brier_score_loss(treated, baseline)),
            "groups": diagnostics, "calibration_deciles": calibration, "households": records}


def plot(summary, output):
    records = summary["households"]
    fig, (hist, calibration) = plt.subplots(1, 2, figsize=(11.4, 4.7), gridspec_kw={"width_ratios": [1.32, 1]})
    fig.patch.set_facecolor("#f2f5f9")
    fig.subplots_adjust(left=.085, right=.965, top=.75, bottom=.19, wspace=.34)
    fig.text(.085, .94, "Propensity to choose the dynamic tariff", weight="bold", fontsize=19, color="#202c3b")
    fig.text(.085, .875, f"Held-out household scores  •  ROC-AUC {summary['auc']:.3f}", fontsize=11, color="#526172")
    bins = np.linspace(0, 1, 21)
    for tariff, label, color in (("flat", "Flat tariff", "#397384"), ("dynamic", "Dynamic tariff", "#9b4562")):
        values = [row["propensity"] for row in records if row["tariff"] == tariff]
        hist.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                  histtype="stepfilled", alpha=.25, color=color)
        hist.hist(values, bins=bins, weights=np.full(len(values), 100 / len(values)),
                  histtype="step", lw=1.6, color=color, label=f"{label} (n={len(values):,})")
    hist.set(xlabel="Predicted probability", ylabel="Households in each tariff group (%)", xlim=(0, 1))
    hist.set_title("Overlap by actual tariff", loc="left")
    hist.legend(frameon=False, loc="upper right", fontsize=9)

    rows = summary["calibration_deciles"]
    x, y = zip(*[(r["predicted"], r["observed"]) for r in rows], strict=True)
    limit = max(max(x), max(y)) + .035
    calibration.plot([0, limit], [0, limit], lw=1, ls="--", color="#647588", label="Perfect calibration")
    calibration.axhline(summary["dynamic_share"], color="#afb8c2", lw=1, ls=":", label="Overall dynamic share")
    calibration.scatter(x, y, color="#9b4562", s=32, zorder=3)
    calibration.set(xlabel="Mean predicted probability", ylabel="Observed dynamic-tariff share",
                    xlim=(0, limit), ylim=(0, limit))
    calibration.set_title("Calibration by score decile", loc="left")
    calibration.legend(frameon=False, loc="lower right", fontsize=8)
    for ax in (hist, calibration):
        ax.grid(axis="y", color="#e1e7ee")
        ax.tick_params(length=0, labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.085, .052, "Histograms show the raw scores. Each tariff group is normalised separately.",
             fontsize=9, color="#526172")
    fig.savefig(output, dpi=185, facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    summary = estimate(args.project)
    plot(summary, args.figure)
    print(json.dumps(summary, indent=2, allow_nan=False))
