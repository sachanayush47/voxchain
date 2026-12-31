"""Sarvam AI realtime speech-to-text on a websocket stream."""

import base64
import json
import logging
from collections.abc import AsyncIterator, Callable

import websockets

from voxchain.protocols.sarvam import (
    FATAL_STT_ERROR_CODES,
    STT_URL,
    STTClientEvent,
    STTServerEvent,
    expect_session_begin,
    open_socket,
    rejection,
)
from voxchain.session import ProviderSession, SessionRejected
from voxchain.stt.base import STTProvider
from voxchain.stt.events import FinalTranscript, PartialTranscript, SpeechStarted, SpeechStopped, STTEvent

logger = logging.getLogger(__name__)

# Codes that the legacy stream took and the realtime stream rejects, with the code to use instead.
REPLACED_LANGUAGE_CODES = {"unknown": "auto", "od-IN": "or-IN"}


class SarvamSTTProvider(STTProvider):
    """Sarvam ``saaras:v4`` realtime transcription. The VAD of Sarvam reports when speech starts and stops.

    ``language_code="auto"`` detects the language. ``mode`` applies to the
    final transcript only (for example ``"translate"`` or ``"codemix"``).
    ``stream_type="fast"`` gives partial transcripts with the lowest latency.
    ``silence_duration_ms`` is the silence that ends a segment. The provider
    does not send other options that are ``None``, so Sarvam's defaults apply.

    ``extra_params`` sends other Sarvam connection parameters without change.
    A value in ``extra_params`` replaces the value of the provider. For the
    full list, see <https://docs.sarvam.ai/api-reference/speech-to-text/transcribe/realtime/ws>.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "saaras:v4",
        mode: str | None = "transcribe",
        language_code: str = "auto",
        sample_rate: int = 16000,
        stream_type: str | None = "fast",
        threshold: float | None = None,
        silence_duration_ms: int | None = 500,
        min_speech_duration_ms: int | None = None,
        prefix_padding_ms: int | None = None,
        prompt: str | None = None,
        keyterms: list[str] | None = None,
        include_partials: bool = False,
        extra_params: dict[str, str | int | float | bool] | None = None,
        connect: Callable = websockets.connect,
    ) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError(f"The Sarvam STT stream takes 8000 or 16000 Hz audio, got {sample_rate}")
        if replacement := REPLACED_LANGUAGE_CODES.get(language_code):
            raise ValueError(f"Sarvam realtime STT does not take {language_code!r}. Use {replacement!r}")
        self.api_key = api_key
        self.model = model
        self.mode = mode
        self.language_code = language_code
        self.sample_rate = sample_rate
        self.stream_type = stream_type
        self.threshold = threshold
        self.silence_duration_ms = silence_duration_ms
        self.min_speech_duration_ms = min_speech_duration_ms
        self.prefix_padding_ms = prefix_padding_ms
        self.prompt = prompt
        self.keyterms = keyterms
        self.include_partials = include_partials
        self.extra_params = extra_params or {}
        self._connect = connect

        self.session = ProviderSession(
            name="Sarvam STT", open=self._open, handle=self.handle_message, rejection=rejection
        )

    def query(self) -> dict:
        """The connection parameters. Sarvam's defaults apply to ``None`` values."""
        return {
            "language_code": self.language_code,
            "model": self.model,
            "mode": self.mode,
            "sample_rate": self.sample_rate,
            "encoding": "linear16",  # voxchain sends PCM16
            "stream_type": self.stream_type,
            "threshold": self.threshold,
            "silence_duration_ms": self.silence_duration_ms,
            "min_speech_duration_ms": self.min_speech_duration_ms,
            "prefix_padding_ms": self.prefix_padding_ms,
            "prompt": self.prompt,
            "keyterms": json.dumps(self.keyterms) if self.keyterms else None,  # Sarvam takes a JSON array
            **self.extra_params,
        }

    async def connect(self) -> None:
        """Open the transcription socket. Raise an error if Sarvam rejects the session."""
        await self.session.connect()

    async def _open(self):
        ws = await open_socket(self._connect, STT_URL, api_key=self.api_key, **self.query())
        try:
            await expect_session_begin(ws)
        except BaseException:
            await ws.close()
            raise
        logger.info(f"Sarvam STT connected | model={self.model} | language={self.language_code}")
        return ws

    async def send_audio(self, pcm: bytes) -> None:
        """Send PCM16 audio at ``sample_rate``. The provider discards audio during a reconnect."""
        audio = base64.b64encode(pcm).decode("ascii")
        await self.session.socket.send({"event": STTClientEvent.AUDIO_INPUT, "audio": audio})

    def receive_events(self) -> AsyncIterator[STTEvent]:
        """Yield events for the life of the conversation, across reconnects."""
        return self.session.events()

    async def disconnect(self) -> None:
        """Close the socket. It is safe to call this more than once."""
        await self.session.close()

    def handle_message(self, message: dict) -> list[STTEvent]:
        """Translate one Sarvam event."""
        text = (message.get("text") or "").strip()
        match message.get("event"):
            case STTServerEvent.VAD_SPEECH_START:
                return [SpeechStarted()]
            case STTServerEvent.VAD_SPEECH_END:
                return [SpeechStopped()]
            case STTServerEvent.TRANSCRIPT_PARTIAL if self.include_partials and text:
                return [PartialTranscript(text)]
            case STTServerEvent.TRANSCRIPT_FINAL:
                logger.debug(f"Sarvam STT: Transcript {text!r}")
                return [FinalTranscript(text)] if text else []
            case STTServerEvent.ERROR if message.get("code") in FATAL_STT_ERROR_CODES:
                raise SessionRejected(f"{message.get('code')}: {message.get('message')}")
            case STTServerEvent.ERROR:
                logger.error(f"Sarvam STT error ({message.get('code')}): {message.get('message')}")
            case other:
                logger.debug(f"Sarvam STT: Ignored {other!r}")
        return []
