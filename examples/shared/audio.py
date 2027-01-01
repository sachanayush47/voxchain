"""The microphone and the speaker of the local examples, through sounddevice."""

import asyncio
import logging
from collections.abc import AsyncIterator

import sounddevice as sd

from voxchain import Output, PlayAudio, StopPlayback

MIC_RATE = 16000
MIC_CHUNK = MIC_RATE // 10  # 100 ms

logger = logging.getLogger(__name__)


async def microphone(stop: asyncio.Event | None = None) -> AsyncIterator[bytes]:
    """Yield 100 ms chunks of PCM16 audio at 16 kHz from the default microphone, until ``stop`` is set."""
    queue: asyncio.Queue[bytes] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def callback(indata, _frames, _time, status):
        if status:
            logger.warning(f"Microphone: {status}")
        loop.call_soon_threadsafe(queue.put_nowait, bytes(indata))

    with sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16", blocksize=MIC_CHUNK, callback=callback):
        while stop is None or not stop.is_set():
            yield await queue.get()


class Speaker:
    """Plays the output events of a pipeline on the default speaker."""

    def __init__(self, sample_rate: int) -> None:
        self.stream = sd.RawOutputStream(samplerate=sample_rate, channels=1, dtype="int16")

    async def play(self, event: Output) -> None:
        """The pipeline callback: play audio, and discard the queued audio at a barge-in."""
        match event:
            case PlayAudio(data=data):
                await asyncio.to_thread(self.stream.write, data)
            case StopPlayback():
                await asyncio.to_thread(self.stream.abort)
                await asyncio.to_thread(self.stream.start)

    def __enter__(self) -> "Speaker":
        self.stream.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stream.stop()
        self.stream.close()
