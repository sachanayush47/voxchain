"""ElevenLabsTTSProvider: one context for each reply, flush markers, cancel with no stale audio, and keep-alive."""

import asyncio
import base64
import urllib.parse

import pytest
import websockets
from websockets.frames import Close

from voxchain.session import SessionClosed
from voxchain.tts import AudioChunk, ElevenLabsTTSProvider, Flushed


class Ticks:
    """A fake sleep that returns only when the test gives it a tick."""

    def __init__(self):
        self.queue = asyncio.Queue()

    async def __call__(self, seconds):
        await self.queue.get()


def _tts(server, **kwargs):
    kwargs.setdefault("sleep", Ticks())
    return ElevenLabsTTSProvider(api_key="key", voice_id="voice 1", connect=server.connect, **kwargs)


def _audio(context: str, data: bytes) -> dict:
    return {"audio": base64.b64encode(data).decode(), "contextId": context}


async def _started(server, **kwargs):
    tts = _tts(server, **kwargs)
    await tts.connect()
    events = []

    async def collect():
        async for event in tts.receive_events():
            events.append(event)

    return tts, events, asyncio.create_task(collect())


def _texts(socket) -> list[dict]:
    return [m for m in socket.sent[1:] if m.get("text") != ""]


async def test_connecting_asks_for_raw_pcm_and_starts_the_socket_with_a_space(plain_server):
    tts = _tts(plain_server)
    await tts.connect()

    socket = plain_server.sockets[0]
    url = urllib.parse.urlsplit(socket.url)
    assert url.path == "/v1/text-to-speech/voice%201/multi-stream-input"
    assert urllib.parse.parse_qs(url.query) == {
        "model_id": ["eleven_flash_v2_5"],
        "output_format": ["pcm_24000"],
        "inactivity_timeout": ["180"],
    }
    assert socket.headers == {"xi-api-key": "key"}
    assert socket.sent == [{"text": " "}]
    await tts.disconnect()


async def test_only_the_first_message_of_a_reply_carries_the_voice_settings(plain_server):
    tts = _tts(plain_server, stability=0.4, speed=1.1)
    await tts.connect()
    await tts.speak("Hello there.")
    await tts.speak("How are you?")

    first, second = _texts(plain_server.sockets[0])
    assert first["text"] == "Hello there. " and first["flush"] is True
    assert first["voice_settings"] == {"stability": 0.4, "speed": 1.1}
    assert second == {"text": "How are you? ", "context_id": first["context_id"], "flush": True}
    await tts.disconnect()


async def test_each_reply_gets_a_new_context_and_one_flushed_after_its_audio(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    socket = plain_server.sockets[0]
    await tts.speak("Hello.")
    await tts.flush()
    await tts.speak("Bye.")
    first, close, second = socket.sent[1:]
    assert close == {"context_id": first["context_id"], "close_context": True}
    assert second["context_id"] != first["context_id"]

    socket.push(**_audio(first["context_id"], b"\x01\x02"))
    socket.push(isFinal=True, contextId=first["context_id"])
    socket.push(isFinal=True, contextId="unknown")  # The provider did not ask for this marker and ignores it
    await settle()

    assert events == [AudioChunk(b"\x01\x02"), Flushed()]
    await tts.disconnect()
    await reader


async def test_cancel_discards_the_audio_and_the_flushed_of_earlier_replies(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    socket = plain_server.sockets[0]
    await tts.speak("First reply.")
    await tts.flush()
    await tts.speak("Second reply.")
    await tts.cancel()
    first, second = socket.sent[1]["context_id"], socket.sent[3]["context_id"]
    assert socket.sent[-1] == {"context_id": second, "close_context": True}

    socket.push(**_audio(first, b"\x01"))
    socket.push(isFinal=True, contextId=first)
    socket.push(**_audio(second, b"\x02"))
    await tts.speak("Third reply.")
    await tts.flush()
    third = socket.sent[-2]["context_id"]
    socket.push(**_audio(third, b"\x03"))
    socket.push(isFinal=True, contextId=third)
    await settle()

    assert events == [AudioChunk(b"\x03"), Flushed()]
    await tts.disconnect()
    await reader


async def test_a_reply_with_no_text_ends_after_the_reply_before_it(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    socket = plain_server.sockets[0]
    await tts.flush()
    await settle()
    assert events == [Flushed()]

    await tts.speak("Hello.")
    await tts.flush()
    await tts.flush()
    await settle()
    assert events == [Flushed()]
    socket.push(isFinal=True, contextId=socket.sent[1]["context_id"])
    await settle()

    assert events == [Flushed(), Flushed(), Flushed()]
    await tts.disconnect()
    await reader


async def test_a_dropped_socket_still_ends_its_replies_and_the_next_reply_opens_its_context_again(plain_server, settle):
    tts, events, reader = await _started(plain_server, stability=0.4)
    await tts.speak("Hello.")
    await tts.flush()
    await tts.speak("More.")
    plain_server.sockets[0].drop()
    await settle()

    assert events == [Flushed()]
    await tts.speak("Again.")
    message = _texts(plain_server.sockets[1])[0]
    assert message["voice_settings"] == {"stability": 0.4}
    await tts.disconnect()
    await reader


async def test_a_missing_voice_ends_the_session_with_no_reconnect(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    reason = "A voice with voice_id voice-1 does not exist."
    plain_server.sockets[0].incoming.put_nowait(websockets.ConnectionClosedError(Close(1008, reason), None))
    await reader

    assert isinstance(events[-1], SessionClosed)
    assert len(plain_server.sockets) == 1
    await tts.disconnect()


async def test_an_idle_socket_gets_a_keep_alive(plain_server, settle):
    ticks = Ticks()
    tts = _tts(plain_server, sleep=ticks)
    await tts.connect()
    ticks.queue.put_nowait(None)
    await settle()

    assert plain_server.sockets[0].sent == [{"text": " "}, {"text": ""}]
    await tts.disconnect()


def test_an_unsupported_sample_rate_fails_at_once():
    with pytest.raises(ValueError, match="12000"):
        ElevenLabsTTSProvider(api_key="key", voice_id="v", sample_rate=12000)


async def test_a_reply_that_ends_with_no_audio_logs_a_warning(plain_server, settle, caplog):
    tts, events, reader = await _started(plain_server)
    socket = plain_server.sockets[0]
    await tts.speak("Hello.")
    await tts.flush()
    socket.push(isFinal=True, contextId=socket.sent[1]["context_id"])
    await settle()

    assert events == [Flushed()]
    assert "ended with no audio" in caplog.text
    await tts.disconnect()
    await reader


async def test_extra_params_reach_the_connection(plain_server):
    tts = _tts(plain_server, extra_params={"seed": 42, "enable_logging": False})
    await tts.connect()

    query = urllib.parse.parse_qs(urllib.parse.urlsplit(plain_server.sockets[0].url).query)
    assert query["seed"] == ["42"]
    assert query["enable_logging"] == ["false"]
    await tts.disconnect()
