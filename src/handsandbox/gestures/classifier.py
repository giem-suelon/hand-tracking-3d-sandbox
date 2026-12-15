"""Runtime gesture predictors: trained model with a rule-based fallback."""

from __future__ import annotations

import logging
import os
from typing import Protocol

import joblib
import numpy as np

from ..config import GESTURE_MODEL_PATH, GESTURES
from .features import N_FEATURES, extract_features
from .rules import rule_gesture

log = logging.getLogger(__name__)


class Predictor(Protocol):
    def predict(self, world_landmarks: np.ndarray, handedness: str) -> tuple[str, float]: ...


class RuleClassifier:
    def predict(self, world_landmarks, handedness="Right") -> tuple[str, float]:
        return rule_gesture(world_landmarks), 1.0


class TrainedClassifier:
    def __init__(self, model_path: str):
        """Load and validate a model; raises ValueError/Exception if unusable."""
        self.model = joblib.load(model_path)
        n_in = getattr(self.model, "n_features_in_", None)
        if n_in != N_FEATURES:
            raise ValueError(f"model expects {n_in} features, code produces {N_FEATURES}")
        classes = set(getattr(self.model, "classes_", []))
        if not classes or not classes <= set(GESTURES):
            raise ValueError(f"model classes {sorted(classes)} not within {GESTURES}")
        smoke = np.random.default_rng(0).normal(0.0, 0.05, (21, 3))
        label, conf = self._model_predict(smoke, "Right")
        if label not in GESTURES or not np.isfinite(conf):
            raise ValueError("smoke prediction invalid")

    def _model_predict(self, world_landmarks, handedness) -> tuple[str, float]:
        proba = self.model.predict_proba(extract_features(world_landmarks, handedness)[None])[0]
        i = int(np.argmax(proba))
        return str(self.model.classes_[i]), float(proba[i])

    def predict(self, world_landmarks, handedness="Right") -> tuple[str, float]:
        """Never raises: bad input or model errors fall back to the rules for this frame."""
        try:
            return self._model_predict(world_landmarks, handedness)
        except Exception as exc:
            log.debug("Model predict failed (%s); rule fallback for this frame", exc)
            try:
                return rule_gesture(world_landmarks), 0.0
            except Exception:
                return "open", 0.0


def load_predictor(path: str = GESTURE_MODEL_PATH) -> Predictor:
    if os.path.exists(path):
        try:
            predictor = TrainedClassifier(path)
            log.info("Gesture classifier: trained model (%s)", path)
            return predictor
        except Exception as exc:  # corrupt / incompatible model file
            log.warning("Could not load %s (%s); using rule classifier", path, exc)
    else:
        log.info("No gesture model at %s", path)
    log.info("Gesture classifier: rule baseline")
    return RuleClassifier()
