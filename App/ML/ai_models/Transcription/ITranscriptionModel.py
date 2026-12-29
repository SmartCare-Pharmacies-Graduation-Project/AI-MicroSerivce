# transcription_interface.py
"""Interface for speech-to-text providers."""

from abc import ABC, abstractmethod

class ITranscriptionModel(ABC):

    @abstractmethod
    def transcribe(self, audio_file) -> str:
        pass