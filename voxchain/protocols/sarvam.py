"""The vocabulary of the Sarvam AI websocket API, which the Sarvam STT and TTS providers share."""

import asyncio
import json
import urllib.parse
from collections.abc import Callable
from enum import StrEnum

import websockets

from voxchain.protocols import compact

STT_URL = "wss://api.sarvam.ai/speech-to-text-realtime/ws"
TTS_URL = "wss://api.sarvam.ai/text-to-speech/ws"

# Error codes for a bad key, no credits or no access. A reconnect cannot fix them.
FATAL_ERROR_CODES = frozenset({"401", "402", "403"})
# Realtime speech-to-text errors for a bad key or a bad parameter. A reconnect cannot fix them.
FATAL_STT_ERROR_CODES = frozenset({"invalid_request", "invalid_model", "invalid_subscription_key"})
HANDSHAKE_TIMEOUT_S = 10.0
# Sarvam closes with 1003 when the account has no credits. A close code from 4000 to 4999 shows a bad parameter.
FATAL_CLOSE_CODES = frozenset({1003, *range(4000, 5000)})
# Sarvam closes a text-to-speech socket after 60 idle seconds, so a ping goes out well before that.
TTS_KEEP_ALIVE_S = 30.0


class STTServerEvent(StrEnum):
    """Events from the realtime speech-to-text socket that voxchain uses."""

    SESSION_BEGIN = "session.begin"
    VAD_SPEECH_START = "vad.speech_start"
    VAD_SPEECH_END = "vad.speech_end"
    TRANSCRIPT_PARTIAL = "transcript.partial"
    TRANSCRIPT_FINAL = "transcript.final"
    ERROR = "error"


class STTClientEvent(StrEnum):
    """Events that voxchain sends to the realtime speech-to-text socket."""

    AUDIO_INPUT = "audio_input"


class TTSClientMessage(StrEnum):
    """Message types that voxchain sends to the text-to-speech socket."""

    CONFIG = "config"
    TEXT = "text"
    FLUSH = "flush"
    PING = "ping"


class TTSServerMessage(StrEnum):
    """Message types that the text-to-speech socket sends."""

    AUDIO = "audio"
    EVENT = "event"
    ERROR = "error"


class TTSEventType(StrEnum):
    """Event types in an ``event`` message."""

    FINAL = "final"


async def open_socket(connect: Callable, url: str, *, api_key: str, **query: str | int | float | bool | None):
    """Connect to a Sarvam socket. Sarvam's defaults apply to ``None`` query values."""
    # The Sarvam query parser accepts only lowercase booleans.
    params = {
        key: ("true" if value else "false") if isinstance(value, bool) else str(value)
        for key, value in compact(query).items()
    }
    return await connect(
        f"{url}?{urllib.parse.urlencode(params)}",
        additional_headers={"Api-Subscription-Key": api_key},
        max_size=None,
    )


async def expect_session_begin(ws) -> None:
    """Wait for ``session.begin``. Raise an error if Sarvam sends an error first."""
    async with asyncio.timeout(HANDSHAKE_TIMEOUT_S):
        async for raw in ws:
            message = json.loads(raw)
            if message.get("event") == STTServerEvent.SESSION_BEGIN:
                return
            if message.get("event") == STTServerEvent.ERROR:
                text = f"Sarvam rejected the session: {message.get('code')}: {message.get('message')}"
                raise PermissionError(text) if message.get("code") in FATAL_STT_ERROR_CODES else ConnectionError(text)
    raise ConnectionError("Sarvam closed the socket before the session began")


def read_error(data: dict) -> tuple[bool, str]:
    """Return whether a Sarvam error message is fatal, and its text. The text is in ``message`` or ``error``."""
    code = data.get("code")
    text = data.get("message") or data.get("error") or "No details"
    return str(code) in FATAL_ERROR_CODES, f"({code}) {text}" if code is not None else text


def rejection(error: Exception) -> str | None:
    """Return the reason if Sarvam refused the session for a cause that a reconnect cannot fix, or ``None``."""
    if isinstance(error, PermissionError):
        return str(error)
    if isinstance(error, websockets.ConnectionClosed) and error.rcvd and error.rcvd.code in FATAL_CLOSE_CODES:
        return f"Close {error.rcvd.code}: {error.rcvd.reason}"
    return None
