"""Runtime gesture predictors: trained model with a rule-based fallback."""

from __future__ import annotations

import logging
import os
from typing import Protocol

import joblib
import numpy as np

from ..config import GESTURE_MODEL_PATH
from .features import extract_features
from .rules import rule_gesture

log = logging.getLogger(__name__)


class Predictor(Protocol):
    def predict(self, world_landmarks: np.ndarray, handedness: str) -> tuple[str, float]: ...


class RuleClassifier:
    def predict(self, world_landmarks, handedness="Right") -> tuple[str, float]:
        return rule_gesture(world_landmarks), 1.0


class TrainedClassifier:
    def __init__(self, model_path: str):
        self.model = joblib.load(model_path)
        self.model.predict_proba  # fail early if not a probabilistic classifier

    def predict(self, world_landmarks, handedness="Right") -> tuple[str, float]:
        proba = self.model.predict_proba(extract_features(world_landmarks, handedness)[None])[0]
        i = int(np.argmax(proba))
        return str(self.model.classes_[i]), float(proba[i])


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
