"""Add fold-specific contrastive encodings to the event-window validation inputs."""
import argparse
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from evaluate_ukds_contrastive_weeks import WIDTHS, encode, fit_encoder, normalize_weeks
from evaluate_ukds_event_ate import SEED
from evaluate_ukds_sb_uplift import OUTER_FOLDS
from evaluate_ukds_weekly_embedding import load_weeks


def prepare(source, households, cache, destination):
    with np.load(source / "fold-inputs.npz") as bundle:
        inputs = {key: bundle[key] for key in bundle.files}
    ids = pd.Index(np.load(households))
    if not ids.is_unique:
        raise ValueError("Validation household IDs must be unique")
    np.testing.assert_array_equal(ids.str.startswith("D"), inputs["dynamic"])

    weeks, _, dates, cached_ids = load_weeks(cache)
    rows = pd.Index(cached_ids).get_indexer(ids)
    if (rows < 0).any():
        raise ValueError("Missing contrastive history for a validation household")
    training = normalize_weeks(weeks[rows][:, dates < np.datetime64("2012-11-01")])
    history = normalize_weeks(weeks[rows][:, dates < np.datetime64("2012-09-01")])
    for fold in range(1, OUTER_FOLDS + 1):
        train, test = inputs[f"train_{fold}"], inputs[f"test_{fold}"]
        fit, _ = train_test_split(train, test_size=.20, random_state=SEED, stratify=inputs["dynamic"][train])
        assert not np.intersect1d(fit, test).size
        for width in WIDTHS:
            encoder = fit_encoder(width, training, fit, SEED + fold)
            inputs[f"contrastive_{width}_{fold}"], _, _ = encode(encoder, history)
            print(f"Contrastive-{width} fold {fold}/{OUTER_FOLDS} ready.", flush=True)
    np.savez(destination / "fold-inputs.npz", **inputs)
    copyfile(source / "calendar.json", destination / "calendar.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--households", type=Path, help="IDs in fold-inputs order, defaults to households.npy in the prepared directory")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    households = args.households or args.prepared / "households.npy"
    prepare(args.prepared, households, args.cache, args.destination)
