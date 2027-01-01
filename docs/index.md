# voxchain

<span class="vx-badge">Beta</span> The API may change between versions.
{ .vx-status }

voxchain is a Python library to build real-time voice agents on LangChain / LangGraph. It connects streaming speech-to-text (STT), your agent and streaming text-to-speech (TTS), and it does the difficult parts of a voice conversation: turn-taking, barge-in, reconnects and the audio streams.

## Features

- **Any LangGraph agent.** Give a voice to a compiled LangGraph graph, with its tools, handoffs and memory. You do not rewrite it for voice.
- **Barge-in on words.** The user interrupts the agent with real words. Background noise and short sounds such as "uh-huh" do not stop it.
- **End-of-turn check.** Smart Turn, a small local model, holds a sentence that sounds incomplete, so a pause does not end the turn.
- **Audio filters.** Remove background noise and far voices before STT.
- **Session report.** The latency of each turn in stages, the transcript, the tool calls and a stereo recording.
- **Many vendors.** Sarvam, OpenAI, ElevenLabs and Deepgram for STT and TTS. You can mix vendors.

## Install

```bash
pip install voxchain
```

You must have Python 3.12 or later. See [Installation](get-started/installation.md) for the optional extras.

## Quick start

```python
import asyncio
import os

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

from voxchain import DeepgramSTTProvider, DeepgramTTSProvider, Output, PlayAudio, StopPlayback, VoxchainPipeline

stt = DeepgramSTTProvider(api_key=os.environ["DEEPGRAM_API_KEY"], sample_rate=16000)
tts = DeepgramTTSProvider(api_key=os.environ["DEEPGRAM_API_KEY"])
agent = create_agent(model=ChatGroq(model="openai/gpt-oss-120b"), tools=[], checkpointer=InMemorySaver())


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

`microphone()` and `speaker` are your audio input and output: a local device, a browser or a phone call. The [examples](https://github.com/sachanayush47/voxchain/tree/master/examples) have complete versions of each.

## How it works

```
Microphone ──▶ STT ──▶ Your LangGraph agent ──▶ TTS ──▶ Your callback (plays the audio)
```

1. The STT provider turns the speech of the user into text, and reports when the user starts and stops.
2. When the user turn is complete, your agent replies. The reply goes to TTS one sentence at a time, so the user hears the first sentence while the agent writes the rest.
3. If the user interrupts with real words, the pipeline stops the reply, and your callback discards the queued audio.

## Next steps

- [Installation](get-started/installation.md): the extras, your first agent and the events that your callback receives.
- [Choose your setup](get-started/choose.md): the recommended STT, TTS, turn-taking and noise settings for your case.
- [Cascaded pipeline](guides/cascaded.md): all the settings, barge-in and the end-of-turn check.
- [Providers](guides/providers.md): the settings of each vendor.
- [Examples](https://github.com/sachanayush47/voxchain/tree/master/examples): a quickstart, a multi-agent graph, a web app and Twilio phone calls.
