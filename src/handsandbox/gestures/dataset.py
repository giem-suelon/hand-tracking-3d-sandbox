"""Gesture sample storage (.npz per recording session) and loading."""

from __future__ import annotations

import glob
import os

import numpy as np

from .features import N_FEATURES, extract_features


def save_samples(path, landmarks, labels, handedness, session_id: str) -> None:
    landmarks = np.asarray(landmarks, dtype=np.float32).reshape(-1, 21, 3)
    n = len(landmarks)
    if not (len(labels) == len(handedness) == n):
        raise ValueError(
            f"length mismatch: {n} landmarks, {len(labels)} labels, {len(handedness)} handedness"
        )
    parent = os.path.dirname(str(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez_compressed(
        path,
        landmarks=landmarks,
        labels=np.asarray(labels, dtype=str),
        handedness=np.asarray(handedness, dtype=str),
        session_id=np.asarray(str(session_id)),
    )


def load_raw(directory: str):
    """Return (landmarks (N,21,3), labels (N,), handedness (N,), groups (N,))."""
    lms, labels, hands, groups = [], [], [], []
    for f in sorted(glob.glob(os.path.join(directory, "*.npz"))):
        with np.load(f, allow_pickle=False) as d:
            n = len(d["labels"])
            lms.append(d["landmarks"].astype(float))
            labels.extend(d["labels"].tolist())
            hands.extend(d["handedness"].tolist())
            groups.extend([str(d["session_id"])] * n)
    if not lms:
        return np.zeros((0, 21, 3)), np.array([], dtype=str), np.array([], dtype=str), np.array([], dtype=str)
    return np.concatenate(lms), np.array(labels), np.array(hands), np.array(groups)


def load_dir(directory: str):
    """Return (X (N,F), y (N,), groups (N,)) with features already extracted."""
    lms, labels, hands, groups = load_raw(directory)
    if len(lms) == 0:
        return np.zeros((0, N_FEATURES)), labels, groups
    X = np.stack([extract_features(l, h) for l, h in zip(lms, hands)])
    return X, labels, groups
