"""Compare X-learner quartile point estimates on the full SB and CM calendars."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ukds_cm_uplift import DIRECTION as CM_DIRECTION, OUTCOMES as CM_OUTCOMES
from evaluate_ukds_event_ate import SEED
from evaluate_ukds_nine_survey_uplift import dr_scores, nuisance
from evaluate_ukds_sb_temporal_uplift import average_by_kind, ranks_in_fold
from evaluate_ukds_sb_uplift import DIRECTION as SB_DIRECTION, OUTCOMES as SB_OUTCOMES, OUTER_FOLDS, learn


WIDTHS = (8, 16, 32)
NAMES = ("manual", *(f"recent_cnn{width}" for width in WIDTHS))


def evaluate(bundle, mode):
    d = bundle["dynamic"]
    event_y = bundle[f"{mode}_y"]
    flat_y = event_y.reshape(len(d), -1)
    manual = pd.DataFrame(bundle["manual"], columns=bundle["history_names"])
    keys, direction = (SB_OUTCOMES, SB_DIRECTION) if mode == "sb" else (CM_OUTCOMES, CM_DIRECTION)
    tie = np.random.default_rng(SEED).permutation(len(d))
    ranks = {name: np.full((len(d), len(keys)), np.nan) for name in NAMES}
    scores = np.full_like(event_y, np.nan)

    def average(values):
        return average_by_kind(values, bundle["sb_kind"]) if mode == "sb" else values.mean(axis=1)

    y = average(event_y)
    for fold in range(1, OUTER_FOLDS + 1):
        train, test = bundle[f"train_{fold}"], bundle[f"test_{fold}"]
        ref = nuisance(manual.iloc[train], flat_y[train], d[train], manual.iloc[test])
        scores[test] = dr_scores(flat_y[test], d[test], ref).reshape(event_y[test].shape)
        profiles = {"manual": manual}
        for width in WIDTHS:
            features = bundle[f"recentcnn{width}_{fold}"]
            assert features.shape == (len(d), width) and np.isfinite(features).all()
            profiles[f"recent_cnn{width}"] = pd.DataFrame(features).add_prefix(f"recentcnn{width}_")
        for name, x in profiles.items():
            fit_x, test_x = x.iloc[train], x.iloc[test]
            e = nuisance(fit_x, y[train], d[train], test_x)[2]
            effect = learn(fit_x, y[train], d[train], test_x, e, x_only=True)["x_learner"]
            ranks[name][test] = ranks_in_fold(effect * direction, tie[test])
        print(f"{mode.upper()} fold {fold}/{OUTER_FOLDS} complete.", flush=True)

    assert all(np.isfinite(a).all() for a in (scores, *ranks.values()))
    result = {}
    adjusted = average(scores) * direction
    for j, key in enumerate(keys):
        result[key] = {}
        for profile, rank in ranks.items():
            ordered = np.lexsort((tie, -rank[:, j]))
            quarters = np.array_split(ordered, 4)
            top = float(adjusted[quarters[0], j].mean())
            bottom = float(adjusted[quarters[-1], j].mean())
            result[key][profile] = {"top_quarter": top, "bottom_quarter": bottom, "top_minus_bottom": top - bottom}
    events = (dict(zip(*np.unique(bundle["sb_kind"], return_counts=True))) if mode == "sb"
              else {"cm": event_y.shape[1]})
    return {"event_counts": {k: int(v) for k, v in events.items()}, "outcomes": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = {mode: evaluate(bundle, mode) for mode in ("sb", "cm")}
    config = json.loads((args.prepared / "calendar.json").read_text())
    output = {"households": config["households"], "outer_folds": OUTER_FOLDS, "results": result,
              "scores": "Common AIPW evaluation with handcrafted history",
              "ranked_features": "Manual full pre-trial history or the static CNN representation only"}
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
