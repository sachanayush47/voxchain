"""ElevenLabsSTTProvider: connection parameters, voice activity from transcripts, and fatal errors."""

import asyncio
import base64
import urllib.parse

import pytest

from voxchain.session import SessionClosed
from voxchain.stt import ElevenLabsSTTProvider, FinalTranscript, PartialTranscript, SpeechStarted, SpeechStopped


@pytest.fixture
def server(plain_server):
    """A fake ElevenLabs server that starts each session, or sends ``server.first`` instead."""
    connect = plain_server.connect
    plain_server.first = {"message_type": "session_started", "session_id": "s1"}

    async def connect_and_start(url, **kwargs):
        socket = await connect(url, **kwargs)
        socket.push(**plain_server.first)
        return socket

    plain_server.connect = connect_and_start
    return plain_server


def _stt(server, **kwargs):
    return ElevenLabsSTTProvider(api_key="key", connect=server.connect, **kwargs)


async def _started(server, **kwargs):
    stt = _stt(server, **kwargs)
    await stt.connect()
    events = []

    async def collect():
        async for event in stt.receive_events():
            events.append(event)

    return stt, events, asyncio.create_task(collect())


async def test_connecting_asks_for_vad_commits_and_leaves_unset_options_to_elevenlabs(server):
    stt = _stt(server, keyterms=["Vetic", "Bulbul"])
    await stt.connect()

    socket = server.sockets[0]
    url = urllib.parse.urlsplit(socket.url)
    assert f"{url.scheme}://{url.netloc}{url.path}" == "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
    assert urllib.parse.parse_qs(url.query) == {
        "model_id": ["scribe_v2_realtime"],
        "audio_format": ["pcm_16000"],
        "commit_strategy": ["vad"],
        "vad_silence_threshold_secs": ["0.5"],
        "keyterms": ["Vetic", "Bulbul"],
    }
    assert socket.headers == {"xi-api-key": "key"}
    await stt.disconnect()


async def test_audio_goes_out_as_uncommitted_base64_chunks(server):
    stt = _stt(server, sample_rate=8000)
    await stt.connect()
    await stt.send_audio(b"\x01\x02")

    assert server.sockets[0].sent == [
        {
            "message_type": "input_audio_chunk",
            "audio_base_64": base64.b64encode(b"\x01\x02").decode(),
            "commit": False,
            "sample_rate": 8000,
        }
    ]
    await stt.disconnect()


async def test_the_first_words_start_speech_and_the_commit_stops_it(server, settle):
    stt, events, reader = await _started(server)
    socket = server.sockets[0]
    socket.push(message_type="partial_transcript", text="")
    socket.push(message_type="partial_transcript", text="book a")
    socket.push(message_type="partial_transcript", text="book a table")
    socket.push(message_type="committed_transcript", text="Book a table.")
    await settle()

    assert events == [SpeechStarted(), SpeechStopped(), FinalTranscript("Book a table.")]
    await stt.disconnect()
    await reader


async def test_partials_come_through_when_asked_for(server, settle):
    stt, events, reader = await _started(server, include_partials=True)
    server.sockets[0].push(message_type="partial_transcript", text="book a")
    await settle()

    assert events == [SpeechStarted(), PartialTranscript("book a")]
    await stt.disconnect()
    await reader


async def test_a_commit_with_no_partial_still_starts_and_stops_speech(server, settle):
    stt, events, reader = await _started(server)
    socket = server.sockets[0]
    socket.push(message_type="committed_transcript", text="")
    socket.push(message_type="committed_transcript", text="Yes.")
    await settle()

    assert events == [SpeechStarted(), SpeechStopped(), FinalTranscript("Yes.")]
    await stt.disconnect()
    await reader


async def test_a_rejected_key_fails_at_connect(server):
    server.first = {"message_type": "auth_error", "error": "Invalid API key"}

    with pytest.raises(PermissionError, match="Invalid API key"):
        await _stt(server).connect()


async def test_a_quota_error_ends_the_session_with_no_reconnect(server, settle):
    stt, events, reader = await _started(server)
    server.sockets[0].push(message_type="quota_exceeded", error="No credits")
    await reader

    assert isinstance(events[-1], SessionClosed)
    assert len(server.sockets) == 1
    await stt.disconnect()


async def test_a_minor_error_does_not_end_the_session(server, settle):
    stt, events, reader = await _started(server)
    socket = server.sockets[0]
    socket.push(message_type="input_error", error="Bad chunk")
    socket.push(message_type="committed_transcript", text="Still here.")
    await settle()

    assert events == [SpeechStarted(), SpeechStopped(), FinalTranscript("Still here.")]
    await stt.disconnect()
    await reader


def test_an_unsupported_sample_rate_fails_at_once():
    with pytest.raises(ValueError, match="12000"):
        ElevenLabsSTTProvider(api_key="key", sample_rate=12000)


async def test_extra_params_reach_the_connection_and_replace_the_values_of_the_provider(server):
    stt = _stt(server, extra_params={"no_verbatim": True, "vad_silence_threshold_secs": 1.0})
    await stt.connect()

    query = urllib.parse.parse_qs(urllib.parse.urlsplit(server.sockets[0].url).query)
    assert query["no_verbatim"] == ["true"]
    assert query["vad_silence_threshold_secs"] == ["1.0"]
    await stt.disconnect()


async def test_background_filtering_is_left_to_elevenlabs_unless_asked_for(server):
    await _stt(server).connect()
    await _stt(server, filter_background_audio=True).connect()

    first, second = (urllib.parse.parse_qs(urllib.parse.urlsplit(s.url).query) for s in server.sockets)
    assert "filter_background_audio" not in first
    assert second["filter_background_audio"] == ["true"]
