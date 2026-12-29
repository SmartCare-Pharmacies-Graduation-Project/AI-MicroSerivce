"""get_intent_model(): loads intent_model.pkl (optionally hash-verified first)."""

from pathlib import Path

from App.config.feature_flags import FeatureFlags
from App.ML.ai_models.LogisticRegression.base import BaseIntentModel
from App.ML.ai_models.LogisticRegression.intent_sklearn_model import SklearnIntentModel


def get_intent_model() -> BaseIntentModel:
    """Central switch for the intent-detection model."""
    model_path = Path(__file__).parent / "intent_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")

    # A pickle executes code when loaded, so optionally prove the file is the
    # one pinned in models/registry.yaml before touching it.
    if FeatureFlags.is_enabled("model_checksum_verification"):
        from App.mlops.registry import get_registry

        get_registry().verify_or_raise("intent_classifier")

    return SklearnIntentModel(str(model_path))
