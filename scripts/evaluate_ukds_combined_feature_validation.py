"""Test three feature combinations with the existing uplift validation protocol."""
import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_ukds_uplift_widths import evaluate
from evaluate_ukds_sb_uplift import OUTER_FOLDS


def run(bundle, calendar):
    # Pick the best single CNN and contrastive width under the existing high-price criterion.
    scores = calendar["selection_scores"]
    cnn = max(("cnn8", "cnn16", "cnn32"), key=scores.__getitem__)
    contrastive = max(("contrastive8", "contrastive16"), key=scores.__getitem__)
    cnn_key = cnn.replace("cnn", "recentcnn")
    contrastive_key = contrastive.replace("contrastive", "contrastive_")
    parts = {
        "manual_cnn": ("manual", cnn_key),
        "manual_contrastive": ("manual", contrastive_key),
        "manual_cnn_contrastive": ("manual", cnn_key, contrastive_key),
    }
    # Keep the base inputs as well so all reported differences are paired with the same baseline.
    payload = {key: bundle[key] for key in ["dynamic", "sb_y", "cm_y", "sb_kind", "manual", "history_names"]}
    profiles = {}
    for fold in range(1, OUTER_FOLDS + 1):
        for part in ("train", "test"):
            key = f"{part}_{fold}"
            payload[key] = bundle[key]
        for name, keys in parts.items():
            arrays = [payload[key] if key == "manual" else bundle[f"{key}_{fold}"] for key in keys]
            values = np.column_stack(arrays)
            payload[f"{name}_{fold}"] = values
            profiles[name] = (name, values.shape[1])
    results = {}
    for mode, keys in (("sb", ("sb_high_signal_kwh", "sb_low_signal_kwh")),
                       ("cm", ("cm_signal_kwh", "cm_share_pp"))):
        dates = [record["day"] for record in calendar["validation_event_dates"][mode]]
        # Use the positions recorded on the original event-only calendar.
        if mode == "sb":
            all_dates = calendar["all_event_dates"]["sb"]
        else:
            all_dates = bundle["cm_days"].tolist()
        indices = [all_dates.index(date) for date in dates]
        ranks = evaluate(payload, mode, profiles, tuple((name, "manual") for name in parts),
                         validation_events=indices, allow_missing_profiles=parts)["validation"]
        for key in keys:
            np.testing.assert_equal(ranks[key]["rankings"]["manual"]["top_minus_bottom"],
                                    calendar["results"][mode][key]["rankings"]["manual"]["top_minus_bottom"])
            results[key] = ranks[key]
    return {"period": calendar["period"], "households": calendar["households"], "cnn": cnn,
            "contrastive": contrastive, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calendar = json.loads((args.prepared / "feature-validation-uplift.json").read_text())
    metadata = json.loads((args.prepared / "calendar.json").read_text())
    calendar["all_event_dates"] = {"sb": [row["day"] for row in metadata["sb_rows"]]}
    with np.load(args.prepared / "fold-inputs.npz") as bundle:
        result = run(bundle, calendar)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
