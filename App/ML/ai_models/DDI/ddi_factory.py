"""
App/ML/ai_models/DDI/ddi_factory.py
-------------------------------------
Central place to construct the DDI (drug-drug interaction) predictor.

Mirrors the pattern used by embedding_factory.py / intent_factory.py: a
single function the rest of the app depends on, so swapping the model
implementation later doesn't require touching callers.
"""
from pathlib import Path
from typing import Optional

from App.config.base import BaseConfig
from App.ML.ai_models.DDI.inference import DDIPredictor
from App.observability.logger import get_logger

logger = get_logger(__name__)


def get_ddi_predictor() -> Optional[DDIPredictor]:
    """
    Build the DDI predictor from the configured checkpoint.

    Returns None (rather than raising) if the checkpoint file isn't present,
    so a missing/not-yet-trained checkpoint degrades the contradiction
    -check feature to a 503 instead of crashing the whole app on startup.
    Callers (ContradictionService) are expected to handle a None predictor.
    """
    checkpoint_path = Path(BaseConfig.DDI_CHECKPOINT_PATH)

    if not checkpoint_path.exists():
        logger.warning(
            f"DDI checkpoint not found at '{checkpoint_path}'. "
            "Drug-drug interaction checking will be unavailable until a "
            "checkpoint is placed there (see DDI_CHECKPOINT_PATH in .env)."
        )
        return None

    try:
        return DDIPredictor(
            checkpoint_path=checkpoint_path,
            device=BaseConfig.DEVICE,
            threshold=BaseConfig.DDI_THRESHOLD,
        )
    except Exception:
        logger.error("Failed to load DDI model", exc_info=True)
        return None
