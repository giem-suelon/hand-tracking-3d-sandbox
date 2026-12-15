"""Train the gesture classifier and compare it with the rule baseline.

Usage: python tools/train_gestures.py [--data data/gestures] [--out models/gestures.joblib]
"""

from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from handsandbox.config import GESTURE_MODEL_PATH, GESTURES  # noqa: E402
from handsandbox.gestures.dataset import load_raw  # noqa: E402
from handsandbox.gestures.features import extract_features  # noqa: E402
from handsandbox.gestures.rules import rule_gesture  # noqa: E402


def _make_model(seed: int):
    return make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=200, random_state=seed))


def _summary(y_true, y_pred) -> dict:
    labels = list(GESTURES)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def evaluate_split(data_dir: str, seed: int = 0):
    """Group-split by session; return (results dict, X, y, fitted-on-train model)."""
    lms, y, hands, groups = load_raw(data_dir)
    if len(set(groups.tolist())) < 2:
        raise ValueError(
            f"Need at least 2 sessions in {data_dir!r} to hold one out for testing "
            f"(found {len(set(groups.tolist()))}). Record more sessions with tools/record_gestures.py."
        )
    X = np.stack([extract_features(l, h) for l, h in zip(lms, hands)])
    train_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(X, y, groups))
    model = _make_model(seed).fit(X[train_idx], y[train_idx])
    model_pred = model.predict(X[test_idx])
    rule_pred = np.array([rule_gesture(l) for l in lms[test_idx]])
    results = {
        "labels": list(GESTURES),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_sessions": sorted(set(groups[test_idx].tolist())),
        "model": _summary(y[test_idx], model_pred),
        "rules": _summary(y[test_idx], rule_pred),
    }
    return results, X, y


def train(data_dir: str, model_out: str, seed: int = 0) -> dict:
    """Evaluate on a held-out session split, then refit on all data and save the model."""
    results, X, y = evaluate_split(data_dir, seed)
    final = _make_model(seed).fit(X, y)
    parent = os.path.dirname(model_out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    joblib.dump(final, model_out)
    results["model_path"] = model_out
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "gestures"))
    ap.add_argument("--out", default=os.path.join(ROOT, GESTURE_MODEL_PATH))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    res = train(a.data, a.out, a.seed)
    print(f"model accuracy: {res['model']['accuracy']:.3f}   rule accuracy: {res['rules']['accuracy']:.3f}")
    print(f"saved {res['model_path']}")


if __name__ == "__main__":
    main()
