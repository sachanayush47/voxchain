"""ElevenLabs text-to-speech on the multi-context websocket."""

import asyncio
import base64
import json
import logging
import urllib.parse
import uuid
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable

import websockets

from voxchain.protocols import compact
from voxchain.protocols.elevenlabs import HOST, TTS_PATH, open_socket, rejection
from voxchain.session import ProviderSession
from voxchain.tts.base import TTSProvider
from voxchain.tts.events import AudioChunk, Flushed, TTSEvent

logger = logging.getLogger(__name__)

SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 44100})
# ElevenLabs closes a context after this many idle seconds (180 is the maximum), and the socket with its last context.
INACTIVITY_TIMEOUT_S = 180
# An empty text keeps the first context of the socket alive, so that an idle socket stays open between replies.
KEEP_ALIVE_S = 60


class ElevenLabsTTSProvider(TTSProvider):
    """ElevenLabs voices on the multi-context websocket, as a stream of raw PCM16.

    Each reply gets its own context. :meth:`flush` closes the context, and
    ElevenLabs then reports its last audio. :meth:`cancel` closes the current
    context, and the provider discards all audio that ElevenLabs still sends
    for the replies before the cancel. Eleven v3 and v4 use another socket, so
    they do not work here.

    The provider does not send options that are ``None``, so ElevenLabs'
    defaults and the stored settings of the voice apply. ``host`` selects a
    regional server, for example ``wss://api.eu.residency.elevenlabs.io``.

    ``extra_params`` sends other connection parameters without change, for
    example ``{"seed": 42}``. A value in ``extra_params`` replaces the value of
    the provider. These are parameters of the socket URL only. For the full list, see
    <https://elevenlabs.io/docs/api-reference/text-to-speech/v-1-text-to-speech-voice-id-multi-stream-input>.
    """

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str,
        model: str = "eleven_flash_v2_5",
        sample_rate: int = 24000,
        language_code: str | None = None,
        stability: float | None = None,
        similarity_boost: float | None = None,
        style: float | None = None,
        speed: float | None = None,
        use_speaker_boost: bool | None = None,
        chunk_length_schedule: list[int] | None = None,
        apply_text_normalization: str | None = None,
        extra_params: dict[str, str | int | float | bool | list[str]] | None = None,
        host: str = HOST,
        connect: Callable = websockets.connect,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"ElevenLabs synthesizes PCM16 at {sorted(SAMPLE_RATES)} Hz, got {sample_rate}")
        self.api_key = api_key
        self.voice_id = voice_id
        self.model = model
        self.sample_rate = sample_rate
        self.language_code = language_code
        self.voice_settings = compact(
            {
                "stability": stability,
                "similarity_boost": similarity_boost,
                "style": style,
                "speed": speed,
                "use_speaker_boost": use_speaker_boost,
            }
        )
        self.chunk_length_schedule = chunk_length_schedule
        self.apply_text_normalization = apply_text_normalization
        self.extra_params = extra_params or {}
        self.host = host
        self._connect = connect

        self.session = ProviderSession(
            name="ElevenLabs TTS",
            open=self._open,
            handle=self.handle_message,
            rejection=rejection,
            keep_alive={"text": ""},
            keep_alive_s=KEEP_ALIVE_S,
            sleep=sleep,
        )
        self._context: str | None = None  # The context of the current reply, until its flush or cancel
        self._opened = False  # Whether the current context got its first message on this socket
        self._closing: deque[str | None] = deque()  # Flushed replies in order. None is a reply with no text
        self._discarded: set[str] = set()  # Contexts of cancelled replies
        self._voiced: set[str] = set()  # Contexts that sent audio

    def context_settings(self) -> dict:
        """The settings that the first message of each context carries. ElevenLabs reads them only there."""
        generation = compact({"chunk_length_schedule": self.chunk_length_schedule})
        return compact({"voice_settings": self.voice_settings or None, "generation_config": generation or None})

    async def connect(self) -> None:
        """Open a synthesis socket and initialize it."""
        await self.session.connect()

    async def _open(self):
        url = f"{self.host}{TTS_PATH.format(voice_id=urllib.parse.quote(self.voice_id, safe=''))}"
        query = {
            "model_id": self.model,
            "output_format": f"pcm_{self.sample_rate}",
            "language_code": self.language_code,
            "inactivity_timeout": INACTIVITY_TIMEOUT_S,
            "apply_text_normalization": self.apply_text_normalization,
            **self.extra_params,
        }
        ws = await open_socket(self._connect, url, api_key=self.api_key, **query)
        try:
            await ws.send(json.dumps({"text": " ", **self.context_settings()}))  # The socket must start with " "
        except BaseException:
            await ws.close()
            raise
        if lost := len(self._closing):
            logger.warning(f"ElevenLabs TTS: The connection dropped before the end of {lost} replies")
            # The new socket never finishes the old contexts, but each flush still owes its Flushed.
            for _ in range(lost):
                self.session.emit(Flushed())
            self._closing.clear()
        self._opened = False  # The new socket does not know the context of the current reply
        self._discarded.clear()
        self._voiced.clear()
        logger.info(f"ElevenLabs TTS connected | model={self.model} | voice={self.voice_id}")
        return ws

    async def speak(self, text: str) -> None:
        """Send a sentence to the context of the current reply, and synthesize it now."""
        if self._context is None:
            self._context, self._opened = uuid.uuid4().hex, False
        message = {"text": f"{text} ", "context_id": self._context, "flush": True}
        if not self._opened:
            message |= self.context_settings()
        if await self.session.socket.send_reliably(message):
            self._opened = True

    async def flush(self) -> None:
        """Close the context of the current reply. A ``Flushed`` follows its last audio."""
        context, self._context = self._context, None
        if context is None:
            if self._closing:
                self._closing.append(None)
            else:
                self.session.emit(Flushed())
            return
        self._closing.append(context)
        await self.session.socket.send_reliably({"context_id": context, "close_context": True})

    async def cancel(self) -> None:
        """Close the current context, and discard the audio of all replies up to now."""
        self._discarded.update(context for context in self._closing if context)
        self._closing.clear()
        context, self._context = self._context, None
        if context is not None:
            self._discarded.add(context)
            await self.session.socket.send({"context_id": context, "close_context": True})

    def receive_events(self) -> AsyncIterator[TTSEvent]:
        """Yield audio and flush markers for the life of the conversation, across reconnects."""
        return self.session.events()

    async def disconnect(self) -> None:
        """Close the socket. It is safe to call this more than once."""
        await self.session.close()

    def handle_message(self, message: dict) -> list[TTSEvent]:
        """Translate one ElevenLabs message."""
        context = message.get("contextId")
        if context in self._discarded:
            if message.get("isFinal"):
                self._discarded.discard(context)
            return []
        events: list[TTSEvent] = []
        if audio := message.get("audio"):
            self._voiced.add(context)
            events.append(AudioChunk(base64.b64decode(audio)))
        if message.get("isFinal") and self._closing and self._closing[0] == context:
            self._closing.popleft()
            if context not in self._voiced:
                # ElevenLabs sends no error when the account cannot use the voice, for example a library voice
                logger.warning(
                    f"ElevenLabs TTS: A reply ended with no audio. Check that the account can use voice {self.voice_id}"
                )
            self._voiced.discard(context)
            events.append(Flushed())
            while self._closing and self._closing[0] is None:  # Replies with no text end after the reply before them
                self._closing.popleft()
                events.append(Flushed())
        if message.get("error"):
            logger.error(f"ElevenLabs TTS error: {message.get('error')}: {message.get('message')}")
        return events
