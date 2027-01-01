"""A pet clinic receptionist that books appointments, with the main voxchain settings and a report of the call.

Run: uv run -m examples.1_agent_with_tools --provider deepgram   (or sarvam, openai, elevenlabs)
"""

import argparse
import asyncio
import json
import logging
import uuid
from datetime import datetime

from examples.shared import MIC_RATE, PROVIDERS, Speaker, microphone, providers, setup
from examples.shared.env import REPO
from voxchain import Output, PipecatSmartTurnDetector, ReplyFinished, StopPlayback, StreamClosed, VoxchainPipeline
from voxchain.filters import LoudnessGate
from voxchain.report import SessionReport

from .graph import GREETING, clinic_graph

logger = logging.getLogger(__name__)


def save_report(report: SessionReport) -> None:
    """Log the transcript and the latency of each turn. Save the report and the stereo recording."""
    folder = REPO / "sessions" / datetime.now().strftime("%Y%m%d-%H%M%S")
    folder.mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps(report.to_dict(), indent=2))
    (folder / "conversation.wav").write_bytes(report.audio.stereo_wav())  # The caller left, the agent right
    logger.info(f"Transcript:\n{report.transcript()}")
    logger.info(f"Latency of each turn:\n{report.waterfall()}")
    logger.info(f"Saved the report and the recording in {folder}")


async def main() -> None:
    """Take one call on the microphone and speaker. The call ends when the agent hangs up, or on Ctrl+C."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=PROVIDERS, default="deepgram")
    args = parser.parse_args()
    setup()

    hang_up = asyncio.Event()
    goodbye = False

    def on_end() -> None:
        nonlocal goodbye
        goodbye = True

    stt, tts = providers(args.provider, input_rate=MIC_RATE)
    with Speaker(tts.sample_rate) as speaker:

        async def on_output(event: Output) -> None:
            await speaker.play(event)
            match event:
                case StopPlayback():
                    logger.info("Barge-in: The agent stops")
                case ReplyFinished() if goodbye:
                    hang_up.set()  # The goodbye played, so the call ends
                case StreamClosed(reason=reason):
                    logger.warning(f"The pipeline stops: {reason}")

        pipeline = VoxchainPipeline(
            stt,
            tts,
            clinic_graph(on_end),
            on_output,
            thread_id=str(uuid.uuid4()),  # The key of the agent memory: one for each call
            greeting=GREETING,  # The caller cannot interrupt the greeting
            audio_filters=[LoudnessGate(sample_rate=MIC_RATE)],  # Silences voices far from the microphone
            # Smart Turn holds a transcript that sounds incomplete ("my dog is... um"), for a maximum of 2 seconds
            end_of_turn=PipecatSmartTurnDetector(sample_rate=MIC_RATE),
            end_of_turn_timeout=2.0,
            # While the agent speaks, only 3 words or a stop word ("stop", "wait") interrupt it
            interrupt_min_words=3,
        )
        logger.info("Call the clinic: speak into your microphone. Use headphones. Press Ctrl+C to stop")
        try:
            await pipeline.run(microphone(stop=hang_up))
        finally:
            save_report(pipeline.report())


if __name__ == "__main__":
    asyncio.run(main())
