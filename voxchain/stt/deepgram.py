"""Deepgram Nova live speech-to-text on a websocket stream."""

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable

import websockets

from voxchain.protocols.deepgram import (
    STT_KEEP_ALIVE_S,
    STT_URL,
    STTClientMessage,
    STTServerMessage,
    open_socket,
)
from voxchain.session import ProviderSession
from voxchain.stt.base import STTProvider
from voxchain.stt.events import FinalTranscript, PartialTranscript, SpeechStarted, SpeechStopped, STTEvent

logger = logging.getLogger(__name__)


class DeepgramSTTProvider(STTProvider):
    """Deepgram ``nova-3`` live transcription. The VAD of Deepgram reports when speech starts.

    Deepgram finalizes a transcript in pieces (``is_final``). The provider joins
    the pieces of a user turn and yields one ``FinalTranscript`` when Deepgram
    detects the end of speech (``speech_final``). ``UtteranceEnd`` ends the
    turn if ``speech_final`` does not come, for example in a noisy room.

    ``endpointing`` is the silence (ms) that ends speech, and ``utterance_end_ms``
    is the longer gap for ``UtteranceEnd`` (1000 at minimum). The provider does
    not send other options that are ``None``, so Deepgram's defaults apply.

    ``extra_params`` sends other Deepgram connection parameters without change.
    A value in ``extra_params`` replaces the value of the provider. For the
    full list, see <https://developers.deepgram.com/reference/speech-to-text/listen-streaming>.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "nova-3",
        language: str | None = "en",
        sample_rate: int = 16000,
        endpointing: int | None = 500,
        utterance_end_ms: int | None = 1000,
        smart_format: bool | None = True,
        keyterms: list[str] | None = None,
        include_partials: bool = False,
        extra_params: dict[str, str | int | float | bool | list[str]] | None = None,
        connect: Callable = websockets.connect,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if utterance_end_ms is not None and utterance_end_ms < 1000:
            raise ValueError(f"Deepgram needs utterance_end_ms of 1000 or more, got {utterance_end_ms}")
        self.api_key = api_key
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.endpointing = endpointing
        self.utterance_end_ms = utterance_end_ms
        self.smart_format = smart_format
        self.keyterms = keyterms
        self.include_partials = include_partials
        self.extra_params = extra_params or {}
        self._connect = connect

        self.session = ProviderSession(
            name="Deepgram STT",
            open=self._open,
            handle=self.handle_message,
            keep_alive={"type": STTClientMessage.KEEP_ALIVE},
            keep_alive_s=STT_KEEP_ALIVE_S,
            sleep=sleep,
        )
        self._pieces: list[str] = []  # The final pieces of the current user turn
        self._speaking = False
        self._turn_start: float | None = None  # Stream time of the first words of the current user turn

    def query(self) -> dict:
        """The connection parameters. Deepgram's defaults apply to ``None`` values."""
        return {
            "model": self.model,
            "language": self.language,
            "encoding": "linear16",
            "sample_rate": self.sample_rate,
            "channels": 1,
            "interim_results": True,  # UtteranceEnd needs interim results
            "vad_events": True,  # The pipeline needs SpeechStarted for barge-in
            "endpointing": self.endpointing,
            "utterance_end_ms": self.utterance_end_ms,
            "smart_format": self.smart_format,
            "keyterm": self.keyterms,
            **self.extra_params,
        }

    async def connect(self) -> None:
        """Open the transcription socket. Raise an error if Deepgram rejects it."""
        await self.session.connect()

    async def _open(self):
        ws = await open_socket(self._connect, STT_URL, api_key=self.api_key, **self.query())
        self._pieces, self._speaking, self._turn_start = [], False, None  # A turn on the old socket never ends here
        logger.info(f"Deepgram STT connected | model={self.model} | language={self.language}")
        return ws

    async def send_audio(self, pcm: bytes) -> None:
        """Send PCM16 audio at ``sample_rate`` as a binary frame. The provider discards audio during a reconnect."""
        await self.session.socket.send(pcm)

    def receive_events(self) -> AsyncIterator[STTEvent]:
        """Yield events for the life of the conversation, across reconnects."""
        return self.session.events()

    async def disconnect(self) -> None:
        """Close the socket. It is safe to call this more than once."""
        await self.session.close()

    def handle_message(self, message: dict) -> list[STTEvent]:
        """Translate one Deepgram message."""
        match message.get("type"):
            case STTServerMessage.SPEECH_STARTED:
                self._speaking = True
                return [SpeechStarted()]
            case STTServerMessage.RESULTS:
                return self._results(message)
            case STTServerMessage.UTTERANCE_END:
                # -1 means that speech_final already ended the turn. An earlier end belongs to the turn before this one.
                last_word_end = message.get("last_word_end", -1)
                if last_word_end < 0 or (self._turn_start is not None and last_word_end < self._turn_start):
                    return []
                return self._end_turn()
            case STTServerMessage.ERROR:
                logger.error(f"Deepgram STT error ({message.get('variant')}): {message.get('description')}")
            case other:
                logger.debug(f"Deepgram STT: Ignored {other!r}")
        return []

    def _results(self, message: dict) -> list[STTEvent]:
        alternatives = (message.get("channel") or {}).get("alternatives") or [{}]
        text = (alternatives[0].get("transcript") or "").strip()
        # Words can come before SpeechStarted, or without it if the VAD of Deepgram misses the start
        events: list[STTEvent] = [SpeechStarted()] if text and not self._speaking else []
        self._speaking = self._speaking or bool(text)
        if text and self._turn_start is None:
            self._turn_start = message.get("start", 0.0)
        if not message.get("is_final"):
            if self.include_partials and text:
                events.append(PartialTranscript(" ".join([*self._pieces, text])))
            return events
        if text:
            self._pieces.append(text)
        return [*events, *self._end_turn()] if message.get("speech_final") else events

    def _end_turn(self) -> list[STTEvent]:
        text = " ".join(self._pieces)
        events: list[STTEvent] = [SpeechStopped()] if self._speaking or text else []
        if text:
            logger.debug(f"Deepgram STT: Transcript {text!r}")
            events.append(FinalTranscript(text))
        self._pieces, self._speaking, self._turn_start = [], False, None
        return events
