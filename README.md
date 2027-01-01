# voxchain

[![PyPI](https://img.shields.io/pypi/v/voxchain)](https://pypi.org/project/voxchain/)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/voxchain/)
[![PyPI Downloads](https://static.pepy.tech/personalized-badge/voxchain?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/voxchain)
[![License](https://img.shields.io/pypi/l/voxchain)](https://github.com/sachanayush47/voxchain/blob/master/LICENSE)
[![Tests](https://github.com/sachanayush47/voxchain/actions/workflows/ci.yml/badge.svg)](https://github.com/sachanayush47/voxchain/actions/workflows/ci.yml)

**Give your LangGraph agent a voice.** voxchain connects streaming speech-to-text, your LangChain / LangGraph agent and streaming text-to-speech into a real-time voice conversation. It does the difficult parts: turn-taking, barge-in, reconnects and the audio streams.

<!-- Demo: put a 30 to 60 second recording of a real call here (the agent speaks, the user interrupts it, the latency report). -->

- **Your agent, unchanged.** Give a voice to any compiled LangGraph graph. You do not rewrite it for a voice framework.
- **Barge-in on words, not noise.** The user interrupts the agent with real words. Background noise and "uh-huh" do not stop it.
- **A report for each call.** The latency of each turn in stages, a timeline, the tool calls and a stereo recording.
- **Many vendors, many languages.** Sarvam, OpenAI, ElevenLabs and Deepgram. Sarvam covers 20+ Indian languages.

> **Status:** beta. The API may change between versions.

## Install

```bash
pip install voxchain
```

You must have Python 3.12 or later. Some features need an extra, for example `pip install "voxchain[smart-turn]"`. See [the extras](https://sachanayush47.github.io/voxchain/#installation).

## Quick start

```python
import asyncio
import os

from langchain.agents import create_agent
from langchain_groq import ChatGroq

from voxchain import DeepgramSTTProvider, DeepgramTTSProvider, Output, PlayAudio, StopPlayback, VoxchainPipeline

stt = DeepgramSTTProvider(api_key=os.environ["DEEPGRAM_API_KEY"], sample_rate=16000)
tts = DeepgramTTSProvider(api_key=os.environ["DEEPGRAM_API_KEY"])
agent = create_agent(model=ChatGroq(model="openai/gpt-oss-120b"), tools=[])  # Your own LangChain/LangGraph agent


async def play(event: Output) -> None:
    match event:
        case PlayAudio(data=data):
            speaker.write(data)  # Raw PCM16 at tts.sample_rate
        case StopPlayback():
            speaker.clear()  # The user interrupted: stop the reply now


async def main() -> None:
    pipeline = VoxchainPipeline(stt, tts, agent, play, greeting="Hi! How can I help you?")
    await pipeline.run(microphone())  # Any async stream of PCM16 audio at stt.sample_rate


asyncio.run(main())
```

`microphone()` and `speaker` are your audio input and output: a local device, a browser or a phone call. The [examples](https://github.com/sachanayush47/voxchain/tree/master/examples/) have complete versions of each.

## Providers

| Vendor | STT | TTS |
|---|---|---|
| Sarvam AI | `SarvamSTTProvider` | `SarvamTTSProvider` |
| OpenAI | `OpenAISTTProvider` | `OpenAITTSProvider` |
| ElevenLabs | `ElevenLabsSTTProvider` | `ElevenLabsTTSProvider` |
| Deepgram | `DeepgramSTTProvider` | `DeepgramTTSProvider` |

You can mix vendors, for example Sarvam STT with ElevenLabs TTS. The OpenAI providers also connect to Azure OpenAI and to other servers with the OpenAI protocol. See [the settings of each provider](https://sachanayush47.github.io/voxchain/guides/providers/).

## Building blocks

Add these to a pipeline when you need them:

| Building block | What it does | Install |
|---|---|---|
| [`PipecatSmartTurnDetector`](https://sachanayush47.github.io/voxchain/guides/cascaded/#end-of-turn-check) | [Smart Turn v3](https://github.com/pipecat-ai/smart-turn) from Pipecat: a small local model that hears if the user finished the sentence, so a pause ("my dog is... um") does not end the turn | `voxchain[smart-turn]` |
| [`HushFilter`](https://sachanayush47.github.io/voxchain/guides/audio-filters/#hushfilter) | Keeps only the voice of the main speaker. Removes background speech and noise, for example a TV | `voxchain[hush]` and the native `weya_nc` library of [Hush](https://github.com/pulp-vision/Hush) |
| [`RNNoiseFilter`](https://sachanayush47.github.io/voxchain/guides/audio-filters/#rnnoisefilter) | Removes steady background noise, for example fans and traffic | `voxchain[noise]` |
| [`LoudnessGate`](https://sachanayush47.github.io/voxchain/guides/audio-filters/#loudnessgate) | Silences voices much quieter than the user, for example a person across the room | — |
| [Word-based barge-in](https://sachanayush47.github.io/voxchain/guides/cascaded/#barge-in) | Only real words interrupt the agent (`interrupt_min_words`). Noise and "uh-huh" do not | — |
| [Session report](https://sachanayush47.github.io/voxchain/guides/session-report/) | `pipeline.report()`: the latency of each turn in stages, the transcript, the tool calls and a stereo recording | — |

```python
from voxchain import PipecatSmartTurnDetector
from voxchain.filters import LoudnessGate, RNNoiseFilter

pipeline = VoxchainPipeline(
    stt,
    tts,
    agent,
    play,
    end_of_turn=PipecatSmartTurnDetector(sample_rate=16000),
    audio_filters=[LoudnessGate(sample_rate=16000), RNNoiseFilter(sample_rate=16000)],
)
```

## Examples

| Example | What it shows |
|---|---|
| [0: Quickstart](https://github.com/sachanayush47/voxchain/tree/master/examples/0_quickstart/) | The smallest agent, on your microphone and speaker |
| [1: A multi-agent graph](https://github.com/sachanayush47/voxchain/tree/master/examples/1_agent_with_tools/) | A pet clinic phone line: a LangGraph graph with tools and handoffs, and the report of the call |
| [2: Web app](https://github.com/sachanayush47/voxchain/tree/master/examples/2_web/) | A FastAPI server and a browser page |
| [3: Phone calls](https://github.com/sachanayush47/voxchain/tree/master/examples/3_twilio/) | The graph of Example 1 on Twilio |

```bash
uv run -m examples.0_quickstart --provider deepgram   # Or sarvam, openai, elevenlabs
```

## Documentation

The full documentation is at **[sachanayush47.github.io/voxchain](https://sachanayush47.github.io/voxchain/)**:

- [Cascaded pipeline](https://sachanayush47.github.io/voxchain/guides/cascaded/): the settings, barge-in and the end-of-turn check
- [Providers](https://sachanayush47.github.io/voxchain/guides/providers/): the settings of each vendor
- [Audio filters](https://sachanayush47.github.io/voxchain/guides/audio-filters/): background noise and far voices
- [Session report](https://sachanayush47.github.io/voxchain/guides/session-report/): latency, transcripts and recordings
- [Architecture](https://sachanayush47.github.io/voxchain/architecture/) and the [API reference](https://sachanayush47.github.io/voxchain/reference/pipeline/)

## Contributing

See [the contributing guide](https://sachanayush47.github.io/voxchain/contributing/): the setup, the tests and how to add a provider.

## License

MIT
