"""The vocabulary of the Deepgram websocket API, which the Deepgram STT and TTS providers share."""

import urllib.parse
from collections.abc import Callable
from enum import StrEnum

from voxchain.protocols import compact

STT_URL = "wss://api.deepgram.com/v1/listen"
TTS_URL = "wss://api.deepgram.com/v1/speak"
# Deepgram closes a listen socket after about 12 seconds with no frame. Audio usually flows, but a pause in the input
# (for example a muted microphone) must not end the session.
STT_KEEP_ALIVE_S = 5.0
# Deepgram ends a speak socket 60 minutes after it opens, so a provider replaces an idle socket a short time before.
MAX_SESSION_AGE_S = 55 * 60


class STTClientMessage(StrEnum):
    """Message types that voxchain sends to the listen socket. Audio goes in binary frames."""

    KEEP_ALIVE = "KeepAlive"


class STTServerMessage(StrEnum):
    """Message types from the listen socket that voxchain uses."""

    RESULTS = "Results"
    SPEECH_STARTED = "SpeechStarted"
    UTTERANCE_END = "UtteranceEnd"
    ERROR = "Error"


class TTSClientMessage(StrEnum):
    """Message types that voxchain sends to the speak socket."""

    SPEAK = "Speak"
    FLUSH = "Flush"
    CLEAR = "Clear"


class TTSServerMessage(StrEnum):
    """Message types from the speak socket that voxchain uses. Audio comes in binary frames."""

    FLUSHED = "Flushed"
    CLEARED = "Cleared"
    WARNING = "Warning"
    ERROR = "Error"


async def open_socket(connect: Callable, url: str, *, api_key: str, **query: str | int | float | bool | list | None):
    """Connect to a Deepgram socket. Deepgram's defaults apply to ``None`` query values."""
    # Deepgram reads lowercase booleans, and a list becomes a repeated parameter (for example keyterm).
    params = {
        key: ("true" if value else "false") if isinstance(value, bool) else value
        for key, value in compact(query).items()
    }
    return await connect(
        f"{url}?{urllib.parse.urlencode(params, doseq=True)}",
        additional_headers={"Authorization": f"Token {api_key}"},
        max_size=None,
    )
