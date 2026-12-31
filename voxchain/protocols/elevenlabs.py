"""The vocabulary of the ElevenLabs websocket API, which the ElevenLabs STT and TTS providers share."""

import asyncio
import json
import re
import urllib.parse
from collections.abc import Callable
from enum import StrEnum

import websockets

from voxchain.protocols import compact

HOST = "wss://api.elevenlabs.io"
STT_PATH = "/v1/speech-to-text/realtime"
TTS_PATH = "/v1/text-to-speech/{voice_id}/multi-stream-input"
HANDSHAKE_TIMEOUT_S = 10.0
# ElevenLabs closes a socket with 1008 and this reason when the voice does not exist. A reconnect cannot fix it.
MISSING_VOICE = re.compile(r"voice with voice_id \S+ does not exist")


class STTClientMessage(StrEnum):
    """Message types that voxchain sends to the realtime speech-to-text socket."""

    INPUT_AUDIO_CHUNK = "input_audio_chunk"


class STTServerMessage(StrEnum):
    """Message types from the realtime speech-to-text socket that voxchain uses."""

    SESSION_STARTED = "session_started"
    PARTIAL_TRANSCRIPT = "partial_transcript"
    COMMITTED_TRANSCRIPT = "committed_transcript"
    AUTH_ERROR = "auth_error"
    QUOTA_EXCEEDED = "quota_exceeded"
    UNACCEPTED_TERMS = "unaccepted_terms"


# Errors for a bad key, no credits or terms that the account did not accept. A reconnect cannot fix them.
FATAL_STT_ERRORS = frozenset(
    {STTServerMessage.AUTH_ERROR, STTServerMessage.QUOTA_EXCEEDED, STTServerMessage.UNACCEPTED_TERMS}
)


async def open_socket(connect: Callable, url: str, *, api_key: str, **query: str | int | float | bool | list | None):
    """Connect to an ElevenLabs socket. ElevenLabs' defaults apply to ``None`` query values."""
    # The query parser of ElevenLabs reads lowercase booleans, and a list becomes a repeated parameter.
    params = {
        key: ("true" if value else "false") if isinstance(value, bool) else value
        for key, value in compact(query).items()
    }
    return await connect(
        f"{url}?{urllib.parse.urlencode(params, doseq=True)}",
        additional_headers={"xi-api-key": api_key},
        max_size=None,
    )


async def expect_session_started(ws) -> None:
    """Wait for ``session_started``. Raise an error if ElevenLabs sends an error first."""
    async with asyncio.timeout(HANDSHAKE_TIMEOUT_S):
        async for raw in ws:
            message = json.loads(raw)
            match message.get("message_type"):
                case STTServerMessage.SESSION_STARTED:
                    return
                case kind if kind in FATAL_STT_ERRORS:
                    raise PermissionError(f"ElevenLabs rejected the session: {kind}: {message.get('error')}")
                case kind if message.get("error"):
                    raise ConnectionError(f"ElevenLabs rejected the session: {kind}: {message.get('error')}")
    raise ConnectionError("ElevenLabs closed the socket before the session started")


def rejection(error: Exception) -> str | None:
    """Return the reason if ElevenLabs refused the session for a cause that a reconnect cannot fix, or ``None``."""
    if isinstance(error, PermissionError):
        return str(error)
    if isinstance(error, websockets.ConnectionClosed) and error.rcvd and MISSING_VOICE.search(error.rcvd.reason):
        return f"Close {error.rcvd.code}: {error.rcvd.reason}"
    return None
