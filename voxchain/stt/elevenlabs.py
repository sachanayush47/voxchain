"""ElevenLabs Scribe realtime speech-to-text on a websocket stream."""

import base64
import logging
from collections.abc import AsyncIterator, Callable

import websockets

from voxchain.protocols.elevenlabs import (
    FATAL_STT_ERRORS,
    HOST,
    STT_PATH,
    STTClientMessage,
    STTServerMessage,
    expect_session_started,
    open_socket,
    rejection,
)
from voxchain.session import ProviderSession, SessionRejected
from voxchain.stt.base import STTProvider
from voxchain.stt.events import FinalTranscript, PartialTranscript, SpeechStarted, SpeechStopped, STTEvent

logger = logging.getLogger(__name__)

SAMPLE_RATES = frozenset({8000, 16000, 22050, 24000, 44100, 48000})


class ElevenLabsSTTProvider(STTProvider):
    """ElevenLabs Scribe transcription. The VAD of ElevenLabs commits each segment after a silence.

    ElevenLabs sends no voice activity events. Thus the provider reports
    ``SpeechStarted`` at the first words of a segment (its first partial
    transcript) and ``SpeechStopped`` when ElevenLabs commits the segment.
    ElevenLabs bills all audio that it receives, silence too.

    ``vad_silence_threshold_secs`` is the silence that ends a segment. The
    provider does not send other options that are ``None``, so ElevenLabs'
    defaults apply. ``language_code=None`` detects the language automatically.
    ``filter_background_audio=True`` makes ElevenLabs remove background noise before it transcribes.
    ``host`` selects a regional server, for example ``wss://api.eu.residency.elevenlabs.io``.

    ``extra_params`` sends other connection parameters without change, for
    example ``{"no_verbatim": True}``. A value in ``extra_params``
    replaces the value of the provider. For the full list, see
    <https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime>.
    Some parameters make ElevenLabs send other messages, for example
    ``diarize``. The provider does not use these messages.
    """

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "scribe_v2_realtime",
        language_code: str | None = None,
        sample_rate: int = 16000,
        vad_silence_threshold_secs: float | None = 0.5,
        vad_threshold: float | None = None,
        min_speech_duration_ms: int | None = None,
        min_silence_duration_ms: int | None = None,
        keyterms: list[str] | None = None,
        filter_background_audio: bool | None = None,
        include_partials: bool = False,
        extra_params: dict[str, str | int | float | bool | list[str]] | None = None,
        host: str = HOST,
        connect: Callable = websockets.connect,
    ) -> None:
        if sample_rate not in SAMPLE_RATES:
            raise ValueError(f"ElevenLabs takes PCM16 audio at {sorted(SAMPLE_RATES)} Hz, got {sample_rate}")
        self.api_key = api_key
        self.model = model
        self.language_code = language_code
        self.sample_rate = sample_rate
        self.vad_silence_threshold_secs = vad_silence_threshold_secs
        self.vad_threshold = vad_threshold
        self.min_speech_duration_ms = min_speech_duration_ms
        self.min_silence_duration_ms = min_silence_duration_ms
        self.keyterms = keyterms
        self.filter_background_audio = filter_background_audio
        self.extra_params = extra_params or {}
        self.include_partials = include_partials
        self.host = host
        self._connect = connect

        self.session = ProviderSession(
            name="ElevenLabs STT", open=self._open, handle=self.handle_message, rejection=rejection
        )
        self._speaking = False

    def query(self) -> dict:
        """The connection parameters. ElevenLabs' defaults apply to ``None`` values."""
        return {
            "model_id": self.model,
            "language_code": self.language_code,
            "audio_format": f"pcm_{self.sample_rate}",
            "commit_strategy": "vad",  # The default is manual, but the pipeline needs ElevenLabs to find each segment
            "vad_silence_threshold_secs": self.vad_silence_threshold_secs,
            "vad_threshold": self.vad_threshold,
            "min_speech_duration_ms": self.min_speech_duration_ms,
            "min_silence_duration_ms": self.min_silence_duration_ms,
            "keyterms": self.keyterms,
            "filter_background_audio": self.filter_background_audio,
            **self.extra_params,
        }

    async def connect(self) -> None:
        """Open the transcription socket. Raise an error if ElevenLabs rejects the session."""
        await self.session.connect()

    async def _open(self):
        ws = await open_socket(self._connect, f"{self.host}{STT_PATH}", api_key=self.api_key, **self.query())
        try:
            await expect_session_started(ws)
        except BaseException:
            await ws.close()
            raise
        self._speaking = False  # A segment on the old socket never commits on this one
        logger.info(f"ElevenLabs STT connected | model={self.model} | language={self.language_code}")
        return ws

    async def send_audio(self, pcm: bytes) -> None:
        """Send PCM16 audio at ``sample_rate``. The provider discards audio during a reconnect."""
        await self.session.socket.send(
            {
                "message_type": STTClientMessage.INPUT_AUDIO_CHUNK,
                "audio_base_64": base64.b64encode(pcm).decode("ascii"),
                "commit": False,
                "sample_rate": self.sample_rate,
            }
        )

    def receive_events(self) -> AsyncIterator[STTEvent]:
        """Yield events for the life of the conversation, across reconnects."""
        return self.session.events()

    async def disconnect(self) -> None:
        """Close the socket. It is safe to call this more than once."""
        await self.session.close()

    def handle_message(self, message: dict) -> list[STTEvent]:
        """Translate one ElevenLabs message."""
        text = (message.get("text") or "").strip()
        match message.get("message_type"):
            case STTServerMessage.PARTIAL_TRANSCRIPT if text:
                events: list[STTEvent] = [] if self._speaking else [SpeechStarted()]
                self._speaking = True
                return [*events, PartialTranscript(text)] if self.include_partials else events
            case STTServerMessage.COMMITTED_TRANSCRIPT:
                logger.debug(f"ElevenLabs STT: Transcript {text!r}")
                # A short segment can commit with no partial transcript before it
                events = [SpeechStarted()] if text and not self._speaking else []
                if self._speaking or text:
                    events.append(SpeechStopped())
                self._speaking = False
                return [*events, FinalTranscript(text)] if text else events
            case kind if kind in FATAL_STT_ERRORS:
                raise SessionRejected(f"{kind}: {message.get('error')}")
            case kind if message.get("error"):
                logger.error(f"ElevenLabs STT error ({kind}): {message.get('error')}")
            case other:
                logger.debug(f"ElevenLabs STT: Ignored {other!r}")
        return []
