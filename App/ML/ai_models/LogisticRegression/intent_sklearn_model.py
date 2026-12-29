"""scikit-learn LogisticRegression intent classifier wrapper."""

import joblib
import numpy as np

from App.ML.ai_models.LogisticRegression.base import BaseIntentModel
from App.observability.metrics import track_inference


class SklearnIntentModel(BaseIntentModel):
    def __init__(self, model_path: str):
        self.model = joblib.load(model_path)

    def predict(self, vector: np.ndarray) -> int:
        vector = np.asarray(vector).reshape(1, -1)
        with track_inference("intent"):
            return int(self.model.predict(vector)[0])
