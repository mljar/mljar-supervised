"""Keep fold-level scoring separate from averaged out-of-fold predictions."""

import numpy as np
import pandas as pd


FOLD_INDEX = ["validation_fold", "validation_row"]


def average_seed_frames(frames, seed_count):
    """Average corresponding seed predictions, preserving each CV fold/repeat."""
    if seed_count == 1:
        return frames
    if not frames or len(frames) % seed_count:
        raise ValueError("Every training seed must complete the same validation folds")
    folds = len(frames) // seed_count
    result = []
    for fold in range(folds):
        aligned = [frames[seed * folds + fold].sort_index() for seed in range(seed_count)]
        first = aligned[0]
        prediction_cols = [c for c in first if "prediction" in c]
        metadata = [c for c in first if c not in prediction_cols]
        for frame in aligned[1:]:
            if not first.index.equals(frame.index) or not first.columns.equals(frame.columns):
                raise ValueError("Training seeds must use identical validation rows and columns")
            if not first[metadata].equals(frame[metadata]):
                raise ValueError("Training seeds disagree on validation targets or weights")
        combined = first.copy()
        combined[prediction_cols] = np.mean(
            [frame[prediction_cols].to_numpy(dtype=float) for frame in aligned], axis=0
        )
        result.append(combined)
    return result


def collect_fold_predictions(frames):
    return pd.concat(frames, keys=range(len(frames)), names=FOLD_INDEX).sort_index()


def has_fold_index(frame):
    return isinstance(frame.index, pd.MultiIndex) and list(frame.index.names) == FOLD_INDEX


def mean_fold_score(metric, target, predictions, sample_weight=None):
    """Give every completed fold equal weight, including across CV repeats."""
    if not has_fold_index(predictions):
        # Legacy OOF artifacts and direct, single-validation-set callers.
        return metric(target, predictions, sample_weight)
    target = np.asarray(target)
    weights = None if sample_weight is None else np.asarray(sample_weight)
    values = np.asarray(predictions)
    scores = [
        metric(target[rows], values[rows], None if weights is None else weights[rows])
        for rows in predictions.groupby(level="validation_fold", sort=False).indices.values()
    ]
    return float(np.mean(scores))


def average_fold_predictions(frame):
    """One prediction per row for stacking, reports and downstream features."""
    if not has_fold_index(frame):
        return frame
    result = frame.groupby(level="validation_row", sort=True).agg(
        {col: "mean" if "prediction" in col else "first" for col in frame.columns}
    )
    result.index.name = None
    return result
