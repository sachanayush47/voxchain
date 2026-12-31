"""Talk to a Groq agent through Deepgram STT and Deepgram TTS, with the Smart Turn end-of-turn check.

Run: uv run -m examples.deepgram [--filter NAME ...]   (needs DEEPGRAM_API_KEY and GROQ_API_KEY)
"""

import asyncio
import os

from examples.common import GREETING, MIC_RATE, Speaker, audio_filters, groq_agent, microphone, options, require, setup
from voxchain import DeepgramSTTProvider, DeepgramTTSProvider, PipecatSmartTurnDetector, VoxchainPipeline


async def main() -> None:
    """Connect the providers and talk until Ctrl+C."""
    args = options(__doc__.splitlines()[0])
    setup()
    require("DEEPGRAM_API_KEY")
    stt = DeepgramSTTProvider(api_key=os.environ["DEEPGRAM_API_KEY"], sample_rate=MIC_RATE)
    tts = DeepgramTTSProvider(api_key=os.environ["DEEPGRAM_API_KEY"])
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
