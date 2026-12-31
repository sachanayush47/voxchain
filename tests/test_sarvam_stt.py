"""SarvamSTTProvider: realtime connection parameters, audio frames, and Sarvam events mapped to STT events."""

import asyncio
import base64
import logging
import urllib.parse

import pytest

from voxchain.session import SessionClosed
from voxchain.stt import FinalTranscript, PartialTranscript, SarvamSTTProvider, SpeechStarted, SpeechStopped


@pytest.fixture
def server(plain_server):
    """A fake Sarvam server that begins each session, or sends ``server.first`` instead."""
    connect = plain_server.connect
    plain_server.first = {"event": "session.begin", "request_id": "r1", "config": {}}

    async def connect_and_begin(url, **kwargs):
        socket = await connect(url, **kwargs)
        socket.push(**plain_server.first)
        return socket

    plain_server.connect = connect_and_begin
    return plain_server


def _stt(server, **kwargs):
    return SarvamSTTProvider(api_key="key", connect=server.connect, **kwargs)


def _query(socket):
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(socket.url).query))


async def _collect(provider, events):
    async for event in provider.receive_events():
        events.append(event)


async def test_connecting_uses_the_realtime_stream_and_leaves_unset_options_to_sarvam(server):
    stt = _stt(server, language_code="hi-IN", keyterms=["Vetic"], extra_params={"silence_duration_ms": 800})
    await stt.connect()

    socket = server.sockets[0]
    assert socket.url.startswith("wss://api.sarvam.ai/speech-to-text-realtime/ws?")
    assert socket.headers == {"Api-Subscription-Key": "key"}
    assert _query(socket) == {
        "language_code": "hi-IN",
        "model": "saaras:v4",
        "mode": "transcribe",
        "sample_rate": "16000",
        "encoding": "linear16",
        "stream_type": "fast",
        "silence_duration_ms": "800",
        "keyterms": '["Vetic"]',
    }
    await stt.disconnect()


async def test_audio_goes_out_base64_in_an_audio_input_event(server):
    stt = _stt(server, sample_rate=8000)
    await stt.connect()
    await stt.send_audio(b"\x01\x02")

    assert server.sockets[0].sent == [{"event": "audio_input", "audio": base64.b64encode(b"\x01\x02").decode()}]
    await stt.disconnect()


def test_events_map_onto_stt_events(server):
    stt = _stt(server)
    assert stt.handle_message({"event": "vad.speech_start", "utterance_idx": 0}) == [SpeechStarted()]
    assert stt.handle_message({"event": "transcript.partial", "utterance_idx": 0, "text": "nam"}) == []
    assert stt.handle_message({"event": "vad.speech_end", "utterance_idx": 0}) == [SpeechStopped()]
    assert stt.handle_message({"event": "transcript.final", "text": "namaste"}) == [FinalTranscript("namaste")]
    assert stt.handle_message({"event": "transcript.final", "text": "  "}) == []


def test_partials_come_through_when_asked_for(server):
    stt = _stt(server, include_partials=True)
    assert stt.handle_message({"event": "transcript.partial", "text": "nam"}) == [PartialTranscript("nam")]
    assert stt.handle_message({"event": "transcript.partial", "text": ""}) == []


def test_a_minor_error_logs_its_code_and_message(server, caplog):
    with caplog.at_level(logging.ERROR):
        error = {"event": "error", "code": "chunk_too_large", "message": "Frame too big", "is_fatal": False}
        assert _stt(server).handle_message(error) == []
    assert "chunk_too_large" in caplog.text and "Frame too big" in caplog.text


async def test_a_bad_parameter_fails_at_connect(server):
    server.first = {"event": "error", "code": "invalid_request", "message": "Bad threshold", "is_fatal": True}

    with pytest.raises(PermissionError, match="Bad threshold"):
        await _stt(server).connect()


async def test_a_fatal_error_during_the_call_ends_the_session_with_no_reconnect(server):
    stt = _stt(server)
    await stt.connect()
    events = []
    reader = asyncio.create_task(_collect(stt, events))
    server.sockets[0].push(event="error", code="invalid_subscription_key", message="Key revoked", is_fatal=True)
    await asyncio.wait_for(reader, 1)

    assert isinstance(events[-1], SessionClosed)
    assert len(server.sockets) == 1


async def test_a_dropped_socket_is_reopened_and_events_keep_flowing(server, settle):
    stt = _stt(server)
    await stt.connect()
    events = []
    reader = asyncio.create_task(_collect(stt, events))
    server.sockets[0].drop()
    await settle()
    server.sockets[1].push(event="transcript.final", text="still here")
    await settle()

    assert events == [FinalTranscript("still here")]
    await stt.disconnect()
    await reader


async def test_running_out_of_credits_ends_the_session_without_reconnect_attempts(server):
    stt = _stt(server)
    await stt.connect()
    events = []
    reader = asyncio.create_task(_collect(stt, events))
    server.sockets[0].close_with(1003, "Credits exhausted. Add credits in the API Dashboard.")
    await asyncio.wait_for(reader, 1)

    assert events == [
        SessionClosed(reason="Session rejected: Close 1003: Credits exhausted. Add credits in the API Dashboard.")
    ]
    assert len(server.sockets) == 1


@pytest.mark.parametrize(("old", "new"), [("unknown", "auto"), ("od-IN", "or-IN")])
def test_a_legacy_language_code_fails_at_once_and_names_its_replacement(old, new):
    with pytest.raises(ValueError, match=new):
        SarvamSTTProvider(api_key="key", language_code=old)


def test_an_unsupported_sample_rate_is_rejected():
    with pytest.raises(ValueError):
        SarvamSTTProvider(api_key="key", sample_rate=44100)
