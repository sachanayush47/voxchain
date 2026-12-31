"""The wire vocabulary of the OpenAI Realtime API, which the OpenAI STT, TTS and speech-to-speech providers share.

Other servers can use this protocol too, for example Azure OpenAI or a self-hosted model.
"""

import asyncio
import json
import re
import time
import urllib.parse
from collections.abc import Callable
from enum import StrEnum

URL = "wss://api.openai.com/v1/realtime"
SAMPLE_RATE = 24000  # The API takes and returns 24 kHz PCM16
BYTES_PER_MS = SAMPLE_RATE * 2 / 1000
# OpenAI ends a session at 60 minutes, so a provider replaces an idle session a short time before that.
MAX_SESSION_AGE_S = 55 * 60
HANDSHAKE_TIMEOUT_S = 10.0
# Normal errors in a race with the server: a cancel after the response ended, or a create while one starts.
EXPECTED_ERROR_CODES = frozenset({"conversation_already_has_active_response", "response_cancel_not_active"})
# OpenAI rejects the full session configuration if a transcription keyword contains one of these characters.
INVALID_KEYWORD = re.compile(r"[<>\r\n]")


class ServerEvent(StrEnum):
    """Event types from OpenAI that voxchain uses."""

    SESSION_UPDATED = "session.updated"
    TRANSCRIPTION_SESSION_UPDATED = "transcription_session.updated"
    INPUT_AUDIO_BUFFER_SPEECH_STARTED = "input_audio_buffer.speech_started"
    INPUT_AUDIO_BUFFER_SPEECH_STOPPED = "input_audio_buffer.speech_stopped"
    INPUT_AUDIO_BUFFER_COMMITTED = "input_audio_buffer.committed"
    CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_DELTA = "conversation.item.input_audio_transcription.delta"
    CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_COMPLETED = "conversation.item.input_audio_transcription.completed"
    CONVERSATION_ITEM_INPUT_AUDIO_TRANSCRIPTION_FAILED = "conversation.item.input_audio_transcription.failed"
    RESPONSE_CREATED = "response.created"
    RESPONSE_OUTPUT_AUDIO_DELTA = "response.output_audio.delta"
    RESPONSE_OUTPUT_AUDIO_TRANSCRIPT_DONE = "response.output_audio_transcript.done"
    RESPONSE_OUTPUT_ITEM_DONE = "response.output_item.done"
    RESPONSE_DONE = "response.done"
    ERROR = "error"


# Servers that copy the older beta protocol confirm a transcription session with transcription_session.updated
SESSION_READY = frozenset({ServerEvent.SESSION_UPDATED, ServerEvent.TRANSCRIPTION_SESSION_UPDATED})


class ClientEvent(StrEnum):
    """Event types voxchain sends to OpenAI."""

    SESSION_UPDATE = "session.update"
    INPUT_AUDIO_BUFFER_APPEND = "input_audio_buffer.append"
    INPUT_AUDIO_BUFFER_COMMIT = "input_audio_buffer.commit"
    CONVERSATION_ITEM_CREATE = "conversation.item.create"
    CONVERSATION_ITEM_TRUNCATE = "conversation.item.truncate"
    CONVERSATION_ITEM_DELETE = "conversation.item.delete"
    RESPONSE_CREATE = "response.create"
    RESPONSE_CANCEL = "response.cancel"


class ItemType(StrEnum):
    """Conversation item types that voxchain builds or examines."""

    MESSAGE = "message"
    FUNCTION_CALL = "function_call"
    FUNCTION_CALL_OUTPUT = "function_call_output"


def check_keywords(keywords: list[str] | None) -> None:
    """Raise ``ValueError`` for a transcription keyword that makes OpenAI reject the session."""
    for keyword in keywords or []:
        if INVALID_KEYWORD.search(keyword):
            raise ValueError(f"Keywords must not contain '<', '>' or line breaks: {keyword!r}")


async def open_session(
    connect: Callable,
    *,
    session: dict,
    api_key: str | None = None,
    url: str = URL,
    headers: dict[str, str] | None = None,
    **query: str,
):
    """Connect to ``url``, configure a session and return the open socket. Raise an error if the server rejects it.

    ``query`` goes into the query string of ``url``: ``model=...`` for a conversation, or
    ``intent="transcription"`` for a transcription session. A value in ``url`` wins. The
    function sends ``api_key`` as a Bearer token if it is set, and adds ``headers``.
    """
    parts = urllib.parse.urlsplit(url)
    query = {**query, **dict(urllib.parse.parse_qsl(parts.query))}
    ws = await connect(
        urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query))),
        additional_headers={**({"Authorization": f"Bearer {api_key}"} if api_key else {}), **(headers or {})},
        max_size=None,
    )
    try:
        # Some servers send no session.created, so the update goes first and only the confirmation counts
        await ws.send(json.dumps({"type": ClientEvent.SESSION_UPDATE, "session": session}))
        # A rejected configuration must show now, because during a call it is too late to use a fallback.
        await _expect_ready(ws)
    except BaseException:
        await ws.close()
        raise
    return ws


async def _expect_ready(ws) -> None:
    deadline = time.monotonic() + HANDSHAKE_TIMEOUT_S
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=max(0.01, deadline - time.monotonic()))
        event = json.loads(raw)
        if event.get("type") in SESSION_READY:
            return
        if event.get("type") == ServerEvent.ERROR:
            error = event.get("error", {})
            raise ConnectionError(f"Realtime server rejected the session: {error.get('message')} ({error.get('code')})")
