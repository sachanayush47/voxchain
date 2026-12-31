"""Deepgram Aura text-to-speech on a websocket stream."""

import logging
import time
from collections.abc import AsyncIterator, Callable

import websockets

from voxchain.protocols.deepgram import MAX_SESSION_AGE_S, TTS_URL, TTSClientMessage, TTSServerMessage, open_socket
from voxchain.session import ProviderSession
from voxchain.tts.base import TTSProvider
from voxchain.tts.events import AudioChunk, Flushed, TTSEvent

logger = logging.getLogger(__name__)

SAMPLE_RATES = frozenset({8000, 16000, 24000, 32000, 48000})


class DeepgramTTSProvider(TTSProvider):
    """Deepgram Aura voices as a stream of raw PCM16.

    Deepgram synthesizes each sentence as it arrives. :meth:`flush` asks for
    the end of the reply, and Deepgram answers with ``Flushed``. :meth:`cancel`
    sends ``Clear``. Deepgram can still send audio from before the clear, so
    the provider discards all audio until Deepgram confirms with ``Cleared``.

    ``extra_params`` sends other Deepgram connection parameters without change.
    A value in ``extra_params`` replaces the value of the provider. For the
    full list, see <https://developers.deepgram.com/reference/text-to-speech/speak-streaming>.
    """

    def __init__(
        self,
        *,
        api_key: str,
        voice: str = "aura-2-thalia-en",
        sample_rate: int = 24000,
        speed: float | None = None,
        extra_params: dict[str, str | int | float | bool] | None = None,
        connect: Callable = websockets.connect,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"Deepgram synthesizes PCM16 at {sorted(SAMPLE_RATES)} Hz, got {sample_rate}")
        self.api_key = api_key
        self.voice = voice
        self.sample_rate = sample_rate
        self.speed = speed
        self.extra_params = extra_params or {}
        self._connect = connect
        self._clock = clock

        self.session = ProviderSession(
            name="Deepgram TTS", open=self._open, handle=self.handle_message, after_message=self._after_message
        )
        self._connected_at = 0.0
        self._pending_flushes = 0
        self._clears = 0  # Clears that Deepgram did not confirm yet. Until then, all output is from before them.
        self._speaking = False  # A reply got text, but not its flush yet

    def query(self) -> dict:
        """The connection parameters. Deepgram's defaults apply to ``None`` values."""
        return {
            "model": self.voice,
            "encoding": "linear16",
            "sample_rate": self.sample_rate,
            "speed": self.speed,
            **self.extra_params,
        }

    async def connect(self) -> None:
        """Open a synthesis socket."""
        await self.session.connect()

    async def _open(self):
        ws = await open_socket(self._connect, TTS_URL, api_key=self.api_key, **self.query())
        if self._pending_flushes:
            logger.warning(f"Deepgram TTS: The connection dropped before the end of {self._pending_flushes} replies")
            # The new socket never answers the old flushes, but each flush still owes its Flushed.
            for _ in range(self._pending_flushes):
                self.session.emit(Flushed())
        self._pending_flushes, self._clears, self._connected_at = 0, 0, self._clock()
        logger.info(f"Deepgram TTS connected | voice={self.voice}")
        return ws

    async def speak(self, text: str) -> None:
        """Queue a sentence for synthesis. Deepgram starts on it at once."""
        self._speaking = True
        # Deepgram joins the texts exactly as it gets them, so each sentence keeps a space at its end.
        await self.session.socket.send_reliably({"type": TTSClientMessage.SPEAK, "text": f"{text} "})

    async def flush(self) -> None:
        """Mark the end of a reply. A ``Flushed`` follows its audio."""
        self._speaking = False
        if await self.session.socket.send_reliably({"type": TTSClientMessage.FLUSH}):
            self._pending_flushes += 1

    async def cancel(self) -> None:
        """Discard all requests up to now. Nothing from before the cancel comes out, not even a ``Flushed``."""
        self._speaking, self._pending_flushes = False, 0
        if await self.session.socket.send({"type": TTSClientMessage.CLEAR}):
            self._clears += 1

    def receive_events(self) -> AsyncIterator[TTSEvent]:
        """Yield audio and flush markers for the life of the conversation, across reconnects."""
        return self.session.events()

    async def disconnect(self) -> None:
        """Close the socket. It is safe to call this more than once."""
        await self.session.close()

    async def _after_message(self) -> None:
        idle = not (self._pending_flushes or self._clears or self._speaking)
        if idle and self._clock() - self._connected_at > MAX_SESSION_AGE_S:
            logger.info("Deepgram TTS: Session replacement before the 60-minute limit")
            await self.session.replace()

    def handle_message(self, message: dict | bytes) -> list[TTSEvent]:
        """Translate one Deepgram message. Audio comes in binary frames."""
        if isinstance(message, bytes):
            return [] if self._clears else [AudioChunk(message)]
        match message.get("type"):
            case TTSServerMessage.CLEARED:
                self._clears = max(0, self._clears - 1)
            case TTSServerMessage.FLUSHED if not self._clears and self._pending_flushes:
                self._pending_flushes -= 1
                return [Flushed()]
            case TTSServerMessage.WARNING:
                logger.warning(f"Deepgram TTS warning ({message.get('code')}): {message.get('description')}")
            case TTSServerMessage.ERROR:
                logger.error(f"Deepgram TTS error: {message}")
            case other:
                logger.debug(f"Deepgram TTS: Ignored {other!r}")
        return []
