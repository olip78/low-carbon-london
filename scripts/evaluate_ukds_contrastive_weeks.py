"""Learn household profiles with a contrastive loss on pairs of pre-trial weeks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from evaluate_ukds_event_ate import SEED
from evaluate_ukds_weekly_embedding import SLOTS, load_weeks
from evaluate_ukds_weekly_uplift import run


WIDTHS = (8, 16)
EPOCHS = 16
BATCH_HOMES = 64
TEMPERATURE = 0.12
NAMES = tuple(f"contrastive_{width}" for width in WIDTHS)


def normalize_weeks(values):
    mean = values.mean(axis=-1, keepdims=True)
    return np.log1p(np.maximum(values, 0) / np.maximum(mean, 1e-4)).astype(np.float32)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def build_encoder(width):
    week = tf.keras.Input((SLOTS, 1))
    filters = [tf.keras.layers.Conv1D(8, size, padding="same", activation="relu")(week)
               for size in (3, 7, 13)]
    pooled = tf.keras.layers.AveragePooling1D(4)(tf.keras.layers.Concatenate()(filters))
    hidden = tf.keras.layers.Dense(64, activation="relu")(tf.keras.layers.Flatten()(pooled))
    embedding = tf.keras.layers.Dense(width)(hidden)
    return tf.keras.Model(week, embedding)


def fit_encoder(width, weeks, fit, seed):
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = build_encoder(width)
    optimizer = tf.keras.optimizers.legacy.Adam(.002)
    available = [np.flatnonzero(np.isfinite(row).all(axis=-1)) for row in weeks]
    if min(len(available[home]) for home in fit) < 2:
        raise ValueError("Every training household needs two distinct complete weeks")

    @tf.function(input_signature=[tf.TensorSpec((None, SLOTS, 1), tf.float32)])
    def update(batch):
        with tf.GradientTape() as tape:
            vectors = tf.math.l2_normalize(encoder(batch, training=True), axis=-1)
            logits = vectors @ tf.transpose(vectors) / TEMPERATURE
            logits = tf.linalg.set_diag(logits, tf.fill([tf.shape(logits)[0]], -1e9))
            # Each adjacent pair shares a household and contains different weeks.
            labels = tf.bitwise.bitwise_xor(tf.range(tf.shape(logits)[0]), 1)
            loss = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(labels, logits))
        optimizer.apply_gradients(zip(tape.gradient(loss, encoder.trainable_variables),
                                      encoder.trainable_variables))

    for _ in range(EPOCHS):
        homes = rng.permutation(fit)
        for start in range(0, len(homes), BATCH_HOMES):
            group = homes[start:start + BATCH_HOMES]
            if len(group) < 2:
                continue
            choices = np.stack([rng.choice(available[home], 2, replace=False) for home in group])
            batch = weeks[group[:, None], choices].reshape(-1, SLOTS, 1)
            update(batch)
    return encoder


def encode(encoder, weeks):
    home, week = np.where(np.isfinite(weeks).all(axis=-1))
    vectors = unit(encoder.predict(weeks[home, week, :, None], batch_size=256, verbose=0))
    sums = np.zeros((len(weeks), vectors.shape[1]), dtype=np.float32)
    np.add.at(sums, home, vectors)
    np.testing.assert_array_less(0, np.bincount(home, minlength=len(weeks)))
    return unit(sums), vectors, home


def retrieval(gallery, queries, homes):
    similarity = queries @ gallery.T
    correct = similarity[np.arange(len(homes)), homes]
    rank = 1 + np.sum(similarity > correct[:, None], axis=1)
    return {"households": len(gallery), "december_weeks": len(queries),
            "top1": float(np.mean(rank <= 1)), "top5": float(np.mean(rank <= 5)),
            "median_rank": float(np.median(rank))}


def evaluate(project, cache):
    weeks, _, dates, ids = load_weeks(cache)
    id_index = pd.Index(ids)
    history = normalize_weeks(weeks[:, dates < np.datetime64("2012-09-01")])
    training = normalize_weeks(weeks[:, dates < np.datetime64("2012-11-01")])
    december = normalize_weeks(weeks[:, dates >= np.datetime64("2012-12-01")])
    del weeks
    diagnostics = []

    def learn_profiles(index, fit, test, fold):
        positions = id_index.get_indexer(index)
        np.testing.assert_array_less(-1, positions)
        history_fold = history[positions]
        december_fold = december[positions[test]]
        train_profiles = training[positions]
        base_gallery = unit(np.nanmean(unit(history_fold[test]), axis=1))
        home, week = np.where(np.isfinite(december_fold).all(axis=-1))
        records = {"fold": fold, "raw_shape": retrieval(base_gallery, unit(december_fold[home, week]), home)}
        extra = {}
        for width, name in zip(WIDTHS, NAMES, strict=True):
            encoder = fit_encoder(width, train_profiles, fit, SEED + fold)
            embedding, _, _ = encode(encoder, history_fold)
            _, queries, home = encode(encoder, december_fold)
            records[name] = retrieval(embedding[test], queries, home)
            extra[name] = pd.DataFrame(embedding, index=index).add_prefix(name + "_")
        diagnostics.append(records)
        return extra

    result = run(project, cache, extra_profiles=learn_profiles, extra_names=NAMES)
    result["contrastive_design"] = {"widths": WIDTHS, "epochs": EPOCHS, "batch_households": BATCH_HOMES,
                                   "temperature": TEMPERATURE, "training_period": "July–October 2012",
                                   "household_profile": "Pooled July–August normalized embeddings",
                                   "weekly_scaling": "log1p of load divided by its weekly mean",
                                   "positive_pairs": "Distinct observed weeks from the same household",
                                   "validation": "December weekly retrieval among held-out households in each fold"}
    result["december_retrieval"] = diagnostics
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    result = evaluate(args.project, args.cache)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
