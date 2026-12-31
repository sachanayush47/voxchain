"""Talk to a Groq agent through ElevenLabs STT and ElevenLabs TTS, with the Smart Turn end-of-turn check.

Run: uv run -m examples.elevenlabs [--filter NAME ...]
Needs ELEVENLABS_API_KEY, ELEVENLABS_VOICE_ID (a voice from your voice library) and GROQ_API_KEY.
"""

import asyncio
import os

from examples.common import GREETING, MIC_RATE, Speaker, audio_filters, groq_agent, microphone, options, require, setup
from voxchain import ElevenLabsSTTProvider, ElevenLabsTTSProvider, PipecatSmartTurnDetector, VoxchainPipeline


async def main() -> None:
    """Connect the providers and talk until Ctrl+C."""
    args = options(__doc__.splitlines()[0])
    setup()
    require("ELEVENLABS_API_KEY", "ELEVENLABS_VOICE_ID")
    stt = ElevenLabsSTTProvider(api_key=os.environ["ELEVENLABS_API_KEY"], language_code="en", sample_rate=MIC_RATE)
    tts = ElevenLabsTTSProvider(api_key=os.environ["ELEVENLABS_API_KEY"], voice_id=os.environ["ELEVENLABS_VOICE_ID"])
    with Speaker(tts.sample_rate) as speaker:
        pipeline = VoxchainPipeline(
            stt,
            tts,
            groq_agent(),
            speaker.play,
            greeting=GREETING,
            end_of_turn=PipecatSmartTurnDetector(sample_rate=MIC_RATE),
            audio_filters=audio_filters(args.filter),
        )
        print("Speak into your microphone. Press Ctrl+C to stop.")
        await pipeline.run(microphone())


if __name__ == "__main__":
    asyncio.run(main())
