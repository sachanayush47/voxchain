"""DeepgramSTTProvider: connection parameters, binary audio, and one final transcript for each user turn."""

import asyncio
import urllib.parse

import pytest

from voxchain.stt import DeepgramSTTProvider, FinalTranscript, PartialTranscript, SpeechStarted, SpeechStopped


def _stt(server, **kwargs):
    return DeepgramSTTProvider(api_key="key", connect=server.connect, **kwargs)


def _results(text: str, *, is_final: bool, speech_final: bool = False, start: float = 0.0) -> dict:
    alternatives = [{"transcript": text}]
    return {
        "type": "Results",
        "is_final": is_final,
        "speech_final": speech_final,
        "start": start,
        "channel": {"alternatives": alternatives},
    }


async def test_connecting_asks_for_voice_activity_and_the_end_of_speech(plain_server):
    stt = _stt(plain_server, keyterms=["Vetic", "Bulbul"], extra_params={"filler_words": True, "endpointing": 300})
    await stt.connect()

    socket = plain_server.sockets[0]
    url = urllib.parse.urlsplit(socket.url)
    assert f"{url.scheme}://{url.netloc}{url.path}" == "wss://api.deepgram.com/v1/listen"
    assert urllib.parse.parse_qs(url.query) == {
        "model": ["nova-3"],
        "language": ["en"],
        "encoding": ["linear16"],
        "sample_rate": ["16000"],
        "channels": ["1"],
        "interim_results": ["true"],
        "vad_events": ["true"],
        "endpointing": ["300"],
        "utterance_end_ms": ["1000"],
        "smart_format": ["true"],
        "keyterm": ["Vetic", "Bulbul"],
        "filler_words": ["true"],
    }
    assert socket.headers == {"Authorization": "Token key"}
    await stt.disconnect()


async def test_audio_goes_out_as_binary_frames(plain_server):
    stt = _stt(plain_server)
    await stt.connect()
    await stt.send_audio(b"\x01\x02")

    assert plain_server.sockets[0].binary == [b"\x01\x02"]
    assert plain_server.sockets[0].sent == []
    await stt.disconnect()


def test_final_pieces_join_into_one_transcript_at_the_end_of_speech(plain_server):
    stt = _stt(plain_server, include_partials=True)
    assert stt.handle_message({"type": "SpeechStarted", "channel": [0, 1], "timestamp": 0.1}) == [SpeechStarted()]
    assert stt.handle_message(_results("book a", is_final=False)) == [PartialTranscript("book a")]
    assert stt.handle_message(_results("Book a table", is_final=True)) == []
    assert stt.handle_message(_results("for four", is_final=False)) == [PartialTranscript("Book a table for four")]
    assert stt.handle_message(_results("for four.", is_final=True, speech_final=True)) == [
        SpeechStopped(),
        FinalTranscript("Book a table for four."),
    ]


def test_partials_stay_inside_unless_asked_for(plain_server):
    stt = _stt(plain_server)
    stt.handle_message({"type": "SpeechStarted"})
    assert stt.handle_message(_results("book a", is_final=False)) == []


def test_words_before_speech_started_still_start_speech(plain_server):
    stt = _stt(plain_server)
    assert stt.handle_message(_results("Yes.", is_final=True, speech_final=True)) == [
        SpeechStarted(),
        SpeechStopped(),
        FinalTranscript("Yes."),
    ]


def test_utterance_end_ends_a_turn_that_speech_final_missed(plain_server):
    stt = _stt(plain_server)
    stt.handle_message({"type": "SpeechStarted"})
    stt.handle_message(_results("Book a table", is_final=True, start=0.2))

    assert stt.handle_message({"type": "UtteranceEnd", "last_word_end": 1.4}) == [
        SpeechStopped(),
        FinalTranscript("Book a table"),
    ]


def test_a_late_utterance_end_does_not_end_the_next_turn(plain_server):
    stt = _stt(plain_server)
    stt.handle_message(_results("First.", is_final=True, speech_final=True, start=0.2))
    assert stt.handle_message({"type": "UtteranceEnd", "last_word_end": -1}) == []

    stt.handle_message({"type": "SpeechStarted"})
    stt.handle_message(_results("Second turn", is_final=True, start=3.0))
    assert stt.handle_message({"type": "UtteranceEnd", "last_word_end": 1.1}) == []  # It belongs to the first turn


def test_noise_that_started_speech_but_gave_no_words_still_stops_it(plain_server):
    stt = _stt(plain_server)
    stt.handle_message({"type": "SpeechStarted"})
    stt.handle_message(_results("", is_final=True, start=0.2))

    assert stt.handle_message({"type": "UtteranceEnd", "last_word_end": 0.5}) == [SpeechStopped()]
    assert stt.handle_message(_results("", is_final=True, speech_final=True)) == []


async def test_an_idle_stream_gets_a_keep_alive(plain_server, settle):
    ticks = asyncio.Queue()

    async def sleep(seconds):
        await ticks.get()

    stt = _stt(plain_server, sleep=sleep)
    await stt.connect()
    ticks.put_nowait(None)
    await settle()

    assert plain_server.sockets[0].sent == [{"type": "KeepAlive"}]
    await stt.disconnect()


def test_a_too_short_utterance_end_fails_at_once():
    with pytest.raises(ValueError, match="1000"):
        DeepgramSTTProvider(api_key="key", utterance_end_ms=500)
