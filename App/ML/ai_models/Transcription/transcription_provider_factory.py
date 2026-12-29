"""Pick the speech-to-text backend (TRANSCRIPTION_PROVIDER=api|local)."""
import os


def get_transcription_provider():
    provider = os.getenv("TRANSCRIPTION_PROVIDER", "api").lower()

    # Imported lazily: faster-whisper is heavy and only needed for "local".
    if provider == "local":
        from App.ML.ai_models.Transcription.WhisperLocalmodel import WhisperLocalService
        return WhisperLocalService()

    from App.ML.ai_models.Transcription.WhisperAPI import WhisperAPIService
    return WhisperAPIService()
