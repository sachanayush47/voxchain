"""The smallest voice agent: talk to an LLM through your microphone and speaker.

Run: uv run -m examples.0_quickstart --provider deepgram   (or sarvam, openai, elevenlabs)
"""

import argparse
import asyncio
import logging

from examples.shared import MIC_RATE, PROVIDERS, Speaker, assistant, microphone, providers, setup
from voxchain import VoxchainPipeline

logger = logging.getLogger(__name__)


async def talk(provider: str) -> None:
    """Connect STT, a LangGraph agent and TTS, and talk until Ctrl+C."""
    stt, tts = providers(provider, input_rate=MIC_RATE)
    with Speaker(tts.sample_rate) as speaker:
        pipeline = VoxchainPipeline(stt, tts, assistant(), speaker.play, greeting="Hi! How can I help you today?")
        await pipeline.run(microphone())


async def main() -> None:
    """Read the command line, then talk until Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=PROVIDERS, default="deepgram")
    args = parser.parse_args()
    setup()
    logger.info("Speak into your microphone. Use headphones, or the agent hears itself. Press Ctrl+C to stop")
    await talk(args.provider)


if __name__ == "__main__":
    asyncio.run(main())
