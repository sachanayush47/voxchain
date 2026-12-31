"""Guards that the OpenAI providers connect to any server that uses the OpenAI Realtime protocol."""

import urllib.parse

import pytest

from voxchain import OpenAISTTProvider, OpenAITTSProvider
from voxchain.realtime import OpenAIRealtimeProvider

AZURE_URL = "wss://example.openai.azure.com/openai/v1/realtime"


class SilentVAD:
    sample_rate = 16000
    window_bytes = 1024

    def speech_probability(self, window):
        return 0.0


PROVIDERS = {
    "stt": lambda **kwargs: OpenAISTTProvider(vad=SilentVAD(), **kwargs),
    "tts": OpenAITTSProvider,
    "realtime": OpenAIRealtimeProvider,
}


@pytest.fixture(params=PROVIDERS)
def make(request, openai_server):
    return lambda **kwargs: PROVIDERS[request.param](connect=openai_server.connect, **kwargs)


def query_of(url: str) -> dict[str, str]:
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))


async def test_the_default_server_is_openai_with_a_bearer_key(make, openai_server):
    provider = make(api_key="key")
    await provider.connect()

    socket = openai_server.sockets[0]
    assert socket.url.startswith("wss://api.openai.com/v1/realtime?")
    assert socket.headers == {"Authorization": "Bearer key"}
    await provider.disconnect()


async def test_a_custom_url_gets_the_query_and_the_bearer_key(make, openai_server):
    provider = make(api_key="azure-key", url=AZURE_URL)
    await provider.connect()

    socket = openai_server.sockets[0]
    assert socket.url.startswith(f"{AZURE_URL}?")
    assert query_of(socket.url).keys() & {"model", "intent"}
    assert socket.headers == {"Authorization": "Bearer azure-key"}
    await provider.disconnect()


async def test_without_an_api_key_only_the_given_headers_go_out(make, openai_server):
    provider = make(url="ws://localhost:8000/v1/realtime", headers={"X-API-Key": "local-key"})
    await provider.connect()

    assert openai_server.sockets[0].headers == {"X-API-Key": "local-key"}
    await provider.disconnect()


async def test_a_query_value_in_the_url_wins(openai_server):
    provider = OpenAITTSProvider(url=f"{AZURE_URL}?model=my-deployment", connect=openai_server.connect)
    await provider.connect()

    assert query_of(openai_server.sockets[0].url) == {"model": "my-deployment"}
    await provider.disconnect()


async def test_a_server_without_session_created_still_connects(make, openai_server):
    openai_server.created = False
    provider = make(api_key="key", url="ws://localhost:8000/v1/realtime")
    await provider.connect()

    assert openai_server.sockets[0].of_type("session.update")
    await provider.disconnect()


async def test_a_beta_transcription_session_confirmation_counts(openai_server):
    openai_server.ready = "transcription_session.updated"
    provider = OpenAISTTProvider(url="ws://localhost:8000/v1/realtime", vad=SilentVAD(), connect=openai_server.connect)
    await provider.connect()

    assert openai_server.sockets[0].of_type("session.update")
    await provider.disconnect()


async def test_a_custom_server_that_rejects_the_session_fails_at_connect(make, openai_server):
    openai_server.reject = True
    provider = make(url="ws://localhost:8000/v1/realtime")

    with pytest.raises(ConnectionError, match="Bad voice"):
        await provider.connect()
