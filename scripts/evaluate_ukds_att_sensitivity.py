"""Estimate the tariff ATT and benchmark plausible bias against no-signal calendars."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_ate_report import boosted_nuisance, household_features
from evaluate_ukds_date_placebo import CALENDAR_DRAWS, candidates, means
from evaluate_ukds_event_ate import BOOTSTRAPS, END, HALF_HOUR, POOLED, PROPENSITY_FLOOR, SEED, START, interval
from evaluate_ukds_event_tlearner import iter_event_outcomes, match, measure, outcomes, read_calendar


def weighted_contrast(y, treated, odds):
    return y[..., treated].mean(axis=-1) - np.average(y[..., ~treated], axis=-1, weights=odds[~treated])


def att_check(y, mu0, treated, odds):
    residual = y - mu0
    point = weighted_contrast(residual.T, treated, odds)
    control, dynamic = np.flatnonzero(~treated), np.flatnonzero(treated)
    rng = np.random.default_rng(SEED)
    draws = np.empty((BOOTSTRAPS, y.shape[1]))
    for b in range(BOOTSTRAPS):
        co = rng.choice(control, len(control), replace=True)
        tr = rng.choice(dynamic, len(dynamic), replace=True)
        draws[b] = residual[tr].mean(axis=0) - np.average(residual[co], axis=0, weights=odds[co])
    return point, draws


def counts(treated):
    return {"dynamic": int(treated.sum()), "flat": int((~treated).sum())}


def evaluate(project):
    dates = pd.date_range(START + HALF_HOUR, END, freq=HALF_HOUR)
    schedule = read_calendar(project)
    real, excluded = match(schedule, dates)
    previous = json.loads((project / "output/eda/event-tlearner.json").read_text())
    reference = json.loads((project / "output/eda/event-ate-report.json").read_text())["full_sample"]
    assert [meta for meta, _, _ in real] == previous["used_events"] and excluded == previous["excluded_events"]
    pools = candidates(schedule, dates, real)
    pseudo = [event for pool in pools for event in pool]
    aggregates = measure(project, dates, [*real, *pseudo])
    frame, history, _, _, _, _ = household_features(project, outcomes(aggregates, real))
    y = frame[list(POOLED)].to_numpy()
    d = frame.index.str.startswith("D")
    assert counts(d) == reference["households"] and history == reference["features"]["history"]
    mu0, mu1, e = boosted_nuisance(frame[history], y, d)
    p = np.clip(e, PROPENSITY_FLOOR, 1 - PROPENSITY_FLOOR)
    odds = p / (1 - p)
    aipw = mu1 - mu0 + d[:, None] * (y - mu1) / p[:, None] - (~d[:, None]) * (y - mu0) / (1 - p[:, None])
    np.testing.assert_allclose(aipw.mean(axis=0),
                               [reference["outcomes"][k]["history"]["aipw"]["estimate"] for k in POOLED],
                               atol=1e-10)
    full_att, full_draws = att_check(y, mu0, d, odds)
    print("Verified the full-sample ATE and computed ATT. Benchmarking placebo calendars.", flush=True)

    by_event = list(iter_event_outcomes(aggregates.loc[:, frame.index], [*real, *pseudo]))
    real_rows = by_event[:len(real)]
    candidate_rows = by_event[len(real):]
    keep = np.ones(len(d), dtype=bool)
    for meta, response in candidate_rows:
        if meta["kind"] == "cm":
            keep &= np.isfinite(response[3])
    small_d, small_odds = d[keep], odds[keep]
    assert counts(small_d) == {"dynamic": 815, "flat": 3066}
    supported = [row for row, pool in zip(real_rows, pools, strict=True) if pool]
    subset_y = means((meta, response[:, keep]) for meta, response in supported)[:, :len(POOLED)]
    assert np.isfinite(subset_y).all()
    # Fit the outcome regressions on the same event subset used in the sensitivity comparison.
    subset_mu0, _, _ = boosted_nuisance(frame.loc[keep, history], subset_y, small_d)
    subset_att, subset_draws = att_check(subset_y, subset_mu0, small_d, small_odds)
    actual_weighted = weighted_contrast(subset_y.T, small_d, small_odds)
    contrasts = [(meta, weighted_contrast(response[:, keep], small_d, small_odds))
                 for meta, response in candidate_rows]
    positions = np.cumsum([0, *map(len, pools)])
    blocks = [contrasts[start:end] for start, end in zip(positions[:-1], positions[1:], strict=True) if end > start]
    rng = np.random.default_rng(SEED)
    placebo = np.stack([means((meta, np.atleast_2d(delta).T)
                             for meta, delta in [block[rng.integers(len(block))] for block in blocks])[0, :len(POOLED)]
                        for _ in range(CALENDAR_DRAWS)])

    result = {}
    for j, key in enumerate(POOLED):
        pseudo_effects = placebo[:, j]
        lo, hi = np.quantile(pseudo_effects, [.025, .975])
        # tau_observed = tau_causal + bias. Use the same-direction endpoint of the placebo range.
        threshold = subset_att[j]
        adverse_bias = float(lo if threshold < 0 else hi)
        result[key] = {
            "ate_report": reference["outcomes"][key]["history"]["aipw"],
            "att_all": interval(full_att[j], full_draws[:, j]),
            "att_overlap_calendar": interval(threshold, subset_draws[:, j]),
            "odds_weighted_real_overlap_calendar": float(actual_weighted[j]),
            "bias_to_erase_att": float(threshold),
            "placebo_95_range": [float(lo), float(hi)],
            "adverse_placebo_bias": adverse_bias,
            "ratio_to_adverse_placebo_bias": float(abs(threshold / adverse_bias)),
            "att_after_adverse_placebo_bias": interval(threshold - adverse_bias, subset_draws[:, j] - adverse_bias),
            "placebos_at_least_as_extreme_in_same_direction": int(
                (np.sign(threshold) * pseudo_effects >= abs(threshold)).sum()),
            "placebo_draws": pseudo_effects.tolist(),
        }
    return {
        "definition": "Tariff ATT on event-minus-matched-no-signal outcome, standardized to dynamic-tariff households.",
        "method": "Cross-fitted augmented ATT with normalized control propensity odds and household bootstrap.",
        "bias_definition": "Treated minus standardized comparison mean in the missing flat-tariff outcome. Subtract bias from the estimated ATT.",
        "placebo_method": "Fixed out-of-fold propensity odds; no outcome regressions for pseudo-calendars. Nearby ordinary dates matched on weekday, hour and duration. Draws are descriptive and share some dates.",
        "calendar_draws": CALENDAR_DRAWS, "bootstrap_draws": BOOTSTRAPS,
        "full_households": counts(d), "placebo_households": counts(small_d),
        "full_events": dict(Counter(meta["kind"] for meta, _, _ in real)),
        "placebo_events": dict(Counter(meta["kind"] for meta, _ in supported)),
        "results": result,
    }


def plot(result, output):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    titles = ("SB · high-price use", "SB · low-price use", "CM · high-price use", "CM · high-price share")
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 5.9), facecolor="#f4f6fa")
    fig.subplots_adjust(left=.085, right=.97, top=.77, bottom=.16, wspace=.28, hspace=.60)
    for ax, title, (key, row) in zip(axes.flat, titles, result["results"].items(), strict=True):
        ax.hist(row["placebo_draws"], bins=26, color="#7b9bad", edgecolor="white", linewidth=.45)
        ax.axvline(0, color="#6e7885", ls="--", lw=1)
        ax.axvline(row["bias_to_erase_att"], color="#9b4564", lw=2)
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("Percentage points" if key.endswith("_pp") else "kWh per household per event", fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Placebo calendars", fontsize=9)
    fig.suptitle("How much bias would erase the estimated response?", x=.085, y=.96, ha="left",
                 fontsize=17, fontweight="bold", color="#202c3b")
    fig.legend(handles=[
        Line2D([], [], lw=7, color="#7b9bad", label="Weighted contrasts on no-signal calendars"),
        Line2D([], [], lw=2, color="#9b4564", label="Bias needed to erase the ATT"),
    ], loc="upper left", bbox_to_anchor=(.08, .902), ncols=2, frameon=False, fontsize=9)
    fig.text(.085, .04, "Each comparison uses the same households and event templates.", fontsize=9, color="#536172")
    fig.savefig(output, dpi=185)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.project)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    plot(result, args.output.with_suffix(".png"))
