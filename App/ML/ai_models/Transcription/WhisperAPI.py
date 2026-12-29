"""Speech-to-text through OpenAI's hosted Whisper."""
import io
import os
from typing import Optional

from App.ML.ai_models.Transcription.ITranscriptionModel import ITranscriptionModel
from App.utils.exceptions import ConfigurationError


class WhisperAPIService(ITranscriptionModel):
    """
    Transcribe audio using the OpenAI Whisper API.

    The API key is validated when the service is *constructed*, not when the
    module is imported — importing this file used to raise at import time and
    took down the entire application whenever OPENAI_API_KEY was unset, even
    with voice search and chat switched off.
    """

    def __init__(self, api_key: Optional[str] = None, client=None):
        if client is None:
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ConfigurationError("OPENAI_API_KEY is not set (required for TRANSCRIPTION_PROVIDER=api)")
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
        self.client = client

    def transcribe(self, audio_file) -> str:
        """
        audio_file: a werkzeug FileStorage (REST) or any upload object with
        ``.read()``/``.stream`` and an optional ``filename`` (gRPC).
        """
        stream = getattr(audio_file, "stream", audio_file)
        content = stream.read()
        if not content:
            return ""

        # OpenAI infers the audio format from the file *name*; a bare stream has
        # none, so always hand it an explicit (name, bytes) pair.
        filename = getattr(audio_file, "filename", None) or getattr(audio_file, "name", None) or "audio.wav"
        if "." not in os.path.basename(str(filename)):
            filename = f"{filename}.wav"

        result = self.client.audio.transcriptions.create(
            model="whisper-1",
            file=(os.path.basename(str(filename)), io.BytesIO(content)),
        )
        return result.text
