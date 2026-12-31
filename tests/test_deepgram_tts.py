"""DeepgramTTSProvider: one flush for each reply, a clear that discards stale audio, and session rotation."""

import asyncio
import urllib.parse

import pytest

from voxchain.tts import AudioChunk, DeepgramTTSProvider, Flushed


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def _tts(server, **kwargs):
    return DeepgramTTSProvider(api_key="key", connect=server.connect, **kwargs)


async def _started(server, **kwargs):
    tts = _tts(server, **kwargs)
    await tts.connect()
    events = []

    async def collect():
        async for event in tts.receive_events():
            events.append(event)

    return tts, events, asyncio.create_task(collect())


async def test_connecting_asks_for_raw_pcm_with_the_voice(plain_server):
    tts = _tts(plain_server, voice="aura-2-apollo-en", speed=1.1, extra_params={"mip_opt_out": True})
    await tts.connect()

    socket = plain_server.sockets[0]
    url = urllib.parse.urlsplit(socket.url)
    assert f"{url.scheme}://{url.netloc}{url.path}" == "wss://api.deepgram.com/v1/speak"
    assert urllib.parse.parse_qs(url.query) == {
        "model": ["aura-2-apollo-en"],
        "encoding": ["linear16"],
        "sample_rate": ["24000"],
        "speed": ["1.1"],
        "mip_opt_out": ["true"],
    }
    assert socket.headers == {"Authorization": "Token key"}
    await tts.disconnect()


async def test_each_sentence_goes_out_at_once_and_each_reply_ends_with_one_flush(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    socket = plain_server.sockets[0]
    await tts.speak("Hello there.")
    await tts.speak("How are you?")
    await tts.flush()

    assert socket.sent == [
        {"type": "Speak", "text": "Hello there. "},
        {"type": "Speak", "text": "How are you? "},
        {"type": "Flush"},
    ]
    socket.incoming.put_nowait(b"\x01\x02")
    socket.push(type="Flushed", sequence_id=0)
    socket.push(type="Flushed", sequence_id=1)  # The provider did not ask for this marker and ignores it
    await settle()

    assert events == [AudioChunk(b"\x01\x02"), Flushed()]
    await tts.disconnect()
    await reader


async def test_cancel_discards_everything_until_deepgram_confirms_the_clear(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    socket = plain_server.sockets[0]
    await tts.speak("First reply.")
    await tts.flush()
    await tts.cancel()
    assert socket.sent[-1] == {"type": "Clear"}
    await tts.speak("Second reply.")
    await tts.flush()

    socket.incoming.put_nowait(b"\x01")  # Audio of the first reply, from before the clear
    socket.push(type="Flushed", sequence_id=0)
    socket.push(type="Cleared", sequence_id=0)
    socket.incoming.put_nowait(b"\x02")
    socket.push(type="Flushed", sequence_id=1)
    await settle()

    assert events == [AudioChunk(b"\x02"), Flushed()]
    await tts.disconnect()
    await reader


async def test_a_dropped_socket_still_ends_its_replies(plain_server, settle):
    tts, events, reader = await _started(plain_server)
    await tts.speak("Hello.")
    await tts.flush()
    plain_server.sockets[0].drop()
    await settle()

    assert events == [Flushed()]
    assert len(plain_server.sockets) == 2
    await tts.disconnect()
    await reader


async def test_an_idle_socket_is_replaced_before_the_60_minute_limit(plain_server, settle):
    clock = Clock()
    tts, events, reader = await _started(plain_server, clock=clock)
    await tts.speak("Hello.")
    await tts.flush()
    clock.now = 56 * 60
    plain_server.sockets[0].push(type="Flushed", sequence_id=0)
    await settle()

    assert events == [Flushed()]
    assert len(plain_server.sockets) == 2
    await tts.disconnect()
    await reader


async def test_an_old_socket_with_a_reply_in_progress_is_not_replaced(plain_server, settle):
    clock = Clock()
    tts, events, reader = await _started(plain_server, clock=clock)
    await tts.speak("Hello.")
    clock.now = 56 * 60
    plain_server.sockets[0].incoming.put_nowait(b"\x01")
    await settle()

    assert events == [AudioChunk(b"\x01")]
    assert len(plain_server.sockets) == 1
    await tts.disconnect()
    await reader


def test_an_unsupported_sample_rate_fails_at_once():
    with pytest.raises(ValueError, match="22050"):
        DeepgramTTSProvider(api_key="key", sample_rate=22050)
