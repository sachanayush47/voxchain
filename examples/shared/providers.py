"""The STT and TTS providers of the examples, selected by vendor name."""

import os

from examples.shared.env import require
from voxchain import (
    DeepgramSTTProvider,
    DeepgramTTSProvider,
    ElevenLabsSTTProvider,
    ElevenLabsTTSProvider,
    OpenAISTTProvider,
    OpenAITTSProvider,
    SarvamSTTProvider,
    SarvamTTSProvider,
    STTProvider,
    TTSProvider,
)

PROVIDERS = ("sarvam", "openai", "elevenlabs", "deepgram")


def providers(name: str, *, input_rate: int, output_rate: int | None = None) -> tuple[STTProvider, TTSProvider]:
    """Return new STT and TTS providers of one vendor. A provider holds one session, so make new ones for each call.

    ``input_rate`` is the sample rate of the user audio. ``output_rate`` asks for TTS audio at this rate, if the vendor
    can give it. Read ``tts.sample_rate`` for the rate that you get: OpenAI always gives 24 kHz.
    """
    match name:
        case "sarvam":
            require("SARVAM_API_KEY")
            key = os.environ["SARVAM_API_KEY"]
            stt = SarvamSTTProvider(api_key=key, language_code="en-IN", sample_rate=input_rate)
            return stt, SarvamTTSProvider(api_key=key, speaker="priya", sample_rate=output_rate or 24000)
        case "openai":
            require("OPENAI_API_KEY")
            key = os.environ["OPENAI_API_KEY"]
            stt = OpenAISTTProvider(api_key=key, languages=["en"], sample_rate=input_rate)
            return stt, OpenAITTSProvider(api_key=key)
        case "elevenlabs":
            require("ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID")
            key = os.environ["ELEVENLABS_API_KEY"]
            stt = ElevenLabsSTTProvider(api_key=key, language_code="en", sample_rate=input_rate)
            tts = ElevenLabsTTSProvider(
                api_key=key, voice_id=os.environ["ELEVENLABS_VOICE_ID"], sample_rate=output_rate or 24000
            )
            return stt, tts
        case "deepgram":
            require("DEEPGRAM_API_KEY")
            key = os.environ["DEEPGRAM_API_KEY"]
            stt = DeepgramSTTProvider(api_key=key, sample_rate=input_rate)
            return stt, DeepgramTTSProvider(api_key=key, sample_rate=output_rate or 24000)
    raise ValueError(f"Unknown provider {name!r}. Use one of {', '.join(PROVIDERS)}")
