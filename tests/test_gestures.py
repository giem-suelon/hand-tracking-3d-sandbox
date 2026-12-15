import numpy as np
import pytest

from tests.gesture_poses import POSES, make_pose
from handsandbox.config import GESTURES
from handsandbox.gestures import classifier, dataset
from handsandbox.gestures.features import N_FEATURES, extract_features
from handsandbox.gestures.rules import rule_gesture
from tools.train_gestures import train


def _rot(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_features_shape():
    assert extract_features(make_pose("open"), "Right").shape == (N_FEATURES,)


@pytest.mark.parametrize("name", POSES)
def test_features_rotation_scale_invariant(name):
    rng = np.random.default_rng(3)
    pts = make_pose(name, rng, noise=0.002)
    moved = 2.0 * (pts @ _rot(rng).T)
    np.testing.assert_allclose(
        extract_features(pts, "Right"), extract_features(moved, "Right"), atol=1e-6
    )


@pytest.mark.parametrize("name", POSES)
def test_features_left_mirrors_right(name):
    right = make_pose(name, handedness="Right")
    left = right * np.array([-1.0, 1.0, 1.0])
    np.testing.assert_allclose(
        extract_features(right, "Right"), extract_features(left, "Left"), atol=1e-6
    )


@pytest.mark.parametrize("hand", ["Right", "Left"])
def test_rules_on_synthetic_poses(hand):
    for name in POSES:
        assert rule_gesture(make_pose(name, handedness=hand)) == name


def _write_sessions(d, n_sessions=2, per=40, seed=0):
    rng = np.random.default_rng(seed)
    for s in range(n_sessions):
        lm, lab, hand = [], [], []
        for name in GESTURES:
            for i in range(per):
                h = "Right" if i % 2 else "Left"
                lm.append(make_pose(name, rng, noise=0.003, handedness=h))
                lab.append(name)
                hand.append(h)
        dataset.save_samples(str(d / f"s{s}.npz"), np.array(lm), np.array(lab), np.array(hand), f"s{s}")


def test_dataset_roundtrip(tmp_path):
    _write_sessions(tmp_path, n_sessions=2, per=3)
    X, y, groups = dataset.load_dir(str(tmp_path))
    assert X.shape == (2 * 4 * 3, N_FEATURES)
    assert set(y) == set(GESTURES)
    assert set(groups) == {"s0", "s1"}
    lm, labels, hands, g = dataset.load_raw(str(tmp_path))
    assert lm.shape == (24, 21, 3) and len(labels) == len(hands) == len(g) == 24


def test_train_on_synthetic_data(tmp_path):
    _write_sessions(tmp_path, per=100)
    out = tmp_path / "m" / "g.joblib"
    res = train(str(tmp_path), str(out))
    assert res["model"]["accuracy"] >= 0.9
    assert 0.0 <= res["rules"]["accuracy"] <= 1.0
    assert out.exists()
    pred = classifier.load_predictor(str(out))
    assert isinstance(pred, classifier.TrainedClassifier)
    label, conf = pred.predict(make_pose("pinch"), "Right")
    assert label == "pinch" and 0.0 < conf <= 1.0


def test_train_requires_two_sessions(tmp_path):
    _write_sessions(tmp_path, n_sessions=1, per=3)
    with pytest.raises(ValueError, match="2 sessions"):
        train(str(tmp_path), str(tmp_path / "m.joblib"))


def test_load_predictor_falls_back_to_rules(tmp_path):
    p = classifier.load_predictor(str(tmp_path / "missing.joblib"))
    assert isinstance(p, classifier.RuleClassifier)
    assert p.predict(make_pose("grab"), "Right") == ("grab", 1.0)
    bad = tmp_path / "bad.joblib"
    bad.write_text("not a model")
    assert isinstance(classifier.load_predictor(str(bad)), classifier.RuleClassifier)


def test_wrong_feature_count_model_falls_back(tmp_path):
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    m = RandomForestClassifier(n_estimators=3).fit(np.random.rand(20, 5), np.array(GESTURES * 5))
    path = tmp_path / "wrong.joblib"
    joblib.dump(m, path)
    assert isinstance(classifier.load_predictor(str(path)), classifier.RuleClassifier)


def test_unknown_classes_model_falls_back(tmp_path):
    import joblib
    from sklearn.ensemble import RandomForestClassifier

    m = RandomForestClassifier(n_estimators=3).fit(np.random.rand(20, N_FEATURES), np.array(["a", "b"] * 10))
    path = tmp_path / "cls.joblib"
    joblib.dump(m, path)
    assert isinstance(classifier.load_predictor(str(path)), classifier.RuleClassifier)


def test_nan_landmarks_return_valid_label(tmp_path):
    _write_sessions(tmp_path)
    train(str(tmp_path), str(tmp_path / "g.joblib"))
    pred = classifier.load_predictor(str(tmp_path / "g.joblib"))
    assert isinstance(pred, classifier.TrainedClassifier)
    bad = np.full((21, 3), np.nan)
    label, conf = pred.predict(bad, "Right")
    assert label in GESTURES and np.isfinite(conf)
    assert classifier.RuleClassifier().predict(bad, "Right")[0] in GESTURES


def test_degenerate_palm_features_finite_or_clear_error():
    f = extract_features(np.zeros((21, 3)), "Right")
    assert f.shape == (N_FEATURES,) and np.all(np.isfinite(f))
    with pytest.raises(ValueError):
        extract_features(np.full((21, 3), np.nan), "Right")


def test_invalid_handedness_raises():
    with pytest.raises(ValueError):
        extract_features(make_pose("open"), "left")


def test_save_samples_length_mismatch(tmp_path):
    with pytest.raises(ValueError):
        dataset.save_samples(str(tmp_path / "x.npz"), np.zeros((3, 21, 3)), ["open"] * 2, ["Right"] * 3, "s")


def test_loso_and_latency_with_three_sessions(tmp_path):
    _write_sessions(tmp_path, n_sessions=3, per=20)
    res = train(str(tmp_path), str(tmp_path / "g.joblib"))
    assert res["loso"]["n_sessions"] == 3 and res["loso"]["model"]["mean"] >= 0.9
    assert res["loso"]["rf"]["mean"] >= 0.9
    assert res["model"]["latency_ms"] > 0 and res["rf"]["latency_ms"] > 0 and "refit" in res["note"]


def test_train_rf_option_and_bad_kind(tmp_path):
    _write_sessions(tmp_path, per=20)
    res = train(str(tmp_path), str(tmp_path / "rf.joblib"), model="rf")
    assert res["saved_model_kind"] == "rf"
    assert isinstance(classifier.load_predictor(str(tmp_path / "rf.joblib")), classifier.TrainedClassifier)
    with pytest.raises(ValueError):
        train(str(tmp_path), str(tmp_path / "x.joblib"), model="svm")


def test_live_model_predict_is_fast(tmp_path):
    import time

    _write_sessions(tmp_path, per=30)
    train(str(tmp_path), str(tmp_path / "g.joblib"))
    pred = classifier.load_predictor(str(tmp_path / "g.joblib"))
    assert isinstance(pred, classifier.TrainedClassifier)
    pose = make_pose("point")
    pred.predict(pose, "Right")  # warm-up
    t0 = time.perf_counter()
    for _ in range(200):
        pred.predict(pose, "Right")
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f"mean predict latency {ms:.3f} ms")
    assert ms < 20.0  # generous: CI / a busy laptop; the README reports the real figure


def test_loso_per_session_is_labelled_and_rules_cover_all_sessions(tmp_path):
    _write_sessions(tmp_path, n_sessions=3, per=10)
    res = train(str(tmp_path), str(tmp_path / "g.joblib"))
    assert set(res["loso"]["model"]["per_session"]) == {"s0", "s1", "s2"}
    assert set(res["loso"]["rf"]["per_session"]) == {"s0", "s1", "s2"}
    assert 0.0 <= res["rules_all"]["accuracy"] <= 1.0 and res["rules_all"]["n"] == 3 * 10 * len(GESTURES)


def test_evaluate_headline_mentions_rules_sessions_and_split(tmp_path):
    from tools.evaluate_gestures import evaluate

    _write_sessions(tmp_path / "data", n_sessions=3, per=10)
    evaluate(str(tmp_path / "data"), str(tmp_path / "out"))
    md = (tmp_path / "out" / "gestures.md").read_text(encoding="utf-8")
    head = md.split("###")[0]
    assert "rule baseline" in head.lower() and "all 3 sessions" in head
    assert "s0" in head and "s1" in head and "s2" in head
    assert "early-stopping" in head and "not grouped by session" in head


def test_train_main_prints_saved_model_metrics(tmp_path, monkeypatch, capsys):
    import sys

    from tools import train_gestures

    _write_sessions(tmp_path, per=20)
    out = tmp_path / "rf.joblib"
    monkeypatch.setattr(sys, "argv", ["train_gestures.py", "--data", str(tmp_path), "--out", str(out), "--model", "rf"])
    train_gestures.main()
    text = capsys.readouterr().out
    first = text.splitlines()[0]
    assert first.startswith("Saved model: random forest (RF-200)") and "held-out accuracy" in first
