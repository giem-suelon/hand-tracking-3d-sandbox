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
    _write_sessions(tmp_path)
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
