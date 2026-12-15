"""Train the gesture classifier and compare it with the rule baseline.

Usage: python tools/train_gestures.py [--data data/gestures] [--out models/gestures.joblib]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from handsandbox.config import GESTURE_MODEL_PATH, GESTURES  # noqa: E402
from handsandbox.gestures.dataset import load_raw  # noqa: E402
from handsandbox.gestures.features import extract_features  # noqa: E402
from handsandbox.gestures.rules import rule_gesture  # noqa: E402


def _make_model(seed: int, kind: str = "mlp"):
    if kind == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=seed)
    elif kind == "rf":
        clf = RandomForestClassifier(n_estimators=200, random_state=seed)
    else:
        raise ValueError(f"model must be 'mlp' or 'rf', got {kind!r}")
    return make_pipeline(StandardScaler(), clf)


def _latency_ms(fn, items, n: int = 200) -> float:
    items = items[:n]
    fn(items[0])  # warm-up
    t0 = time.perf_counter()
    for it in items:
        fn(it)
    return (time.perf_counter() - t0) / len(items) * 1000


def _summary(y_true, y_pred) -> dict:
    labels = list(GESTURES)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def _load(data_dir: str):
    lms, y, hands, groups = load_raw(data_dir)
    n_sessions = len(set(groups.tolist()))
    if n_sessions < 2:
        raise ValueError(
            f"Need at least 2 sessions in {data_dir!r} to hold one out for testing "
            f"(found {n_sessions}). Record more sessions with tools/record_gestures.py."
        )
    X = np.stack([extract_features(l, h) for l, h in zip(lms, hands)])
    return lms, y, hands, groups, X


def _evaluate(lms, y, hands, groups, X, seed: int) -> dict:
    train_idx, test_idx = next(GroupShuffleSplit(1, test_size=0.25, random_state=seed).split(X, y, groups))
    y_test = y[test_idx]
    results = {
        "labels": list(GESTURES),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "test_sessions": sorted(set(groups[test_idx].tolist())),
        "note": "Metrics are from held-out session(s); the saved model is refit on all sessions.",
    }
    # "model" is the live MLP; "rf" is the RF-200 comparison.
    for key, kind in (("model", "mlp"), ("rf", "rf")):
        m = _make_model(seed, kind).fit(X[train_idx], y[train_idx])
        results[key] = _summary(y_test, m.predict(X[test_idx]))
        results[key]["latency_ms"] = _latency_ms(
            lambda i: m.predict_proba(extract_features(lms[i], hands[i])[None]), list(test_idx))
    rule_all = np.array([rule_gesture(l) for l in lms])
    rule_pred = rule_all[test_idx]
    results["rules"] = _summary(y_test, rule_pred)
    results["rules"]["latency_ms"] = _latency_ms(lambda i: rule_gesture(lms[i]), list(test_idx))
    # The rules are not trained, so every session is fair test data for them.
    results["rules_all"] = {"accuracy": float(accuracy_score(y, rule_all)), "n": int(len(y))}
    n_sessions = len(set(groups.tolist()))
    results["n_sessions"] = n_sessions
    if n_sessions >= 3:
        results["loso"] = {"n_sessions": n_sessions}
        for key, kind in (("model", "mlp"), ("rf", "rf")):
            per: dict[str, float] = {}
            for tr, te in LeaveOneGroupOut().split(X, y, groups):
                m = _make_model(seed, kind).fit(X[tr], y[tr])
                per[str(groups[te][0])] = float(accuracy_score(y[te], m.predict(X[te])))
            accs = list(per.values())
            results["loso"][key] = {"mean": float(np.mean(accs)), "std": float(np.std(accs)), "per_session": per}
    return results


def evaluate_split(data_dir: str, seed: int = 0) -> dict:
    """Evaluate on a session-grouped split (and leave-one-session-out if >= 3 sessions)."""
    lms, y, hands, groups, X = _load(data_dir)
    return _evaluate(lms, y, hands, groups, X, seed)


def train(data_dir: str, model_out: str, seed: int = 0, model: str = "mlp") -> dict:
    """Evaluate on a held-out session split, then refit on ALL data and save the model.

    Reported metrics come from the held-out session(s) only; the saved model is a
    different fit (all sessions). `model` is "mlp" (live default) or "rf". Returns the evaluation dict plus 'model_path'.
    """
    if model not in ("mlp", "rf"):
        raise ValueError(f"model must be 'mlp' or 'rf', got {model!r}")
    lms, y, hands, groups, X = _load(data_dir)
    results = _evaluate(lms, y, hands, groups, X, seed)
    final = _make_model(seed, model).fit(X, y)
    parent = os.path.dirname(model_out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    joblib.dump(final, model_out)
    results["model_path"] = model_out
    results["saved_model_kind"] = model
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "gestures"))
    ap.add_argument("--out", default=os.path.join(ROOT, GESTURE_MODEL_PATH))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", choices=("mlp", "rf"), default="mlp")
    a = ap.parse_args()
    res = train(a.data, a.out, a.seed, a.model)
    key, name = {"mlp": ("model", "MLP"), "rf": ("rf", "random forest (RF-200)")}[a.model]
    print(f"Saved model: {name}, held-out accuracy {res[key]['accuracy']:.3f}")
    print(f"Comparison on the same held-out session(s): MLP {res['model']['accuracy']:.3f}   "
          f"RF-200 {res['rf']['accuracy']:.3f}   rules {res['rules']['accuracy']:.3f}")
    if "loso" in res:
        print(f"LOSO accuracy MLP {res['loso']['model']['mean']:.3f} +/- {res['loso']['model']['std']:.3f}, "
              f"RF {res['loso']['rf']['mean']:.3f} +/- {res['loso']['rf']['std']:.3f}")
    print(res["note"])
    print(f"saved {res['model_path']}")


if __name__ == "__main__":
    main()
