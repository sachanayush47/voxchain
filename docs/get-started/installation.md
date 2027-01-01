# Installation

```bash
pip install voxchain
```

You must have Python 3.12 or later. Install an extra only for the feature that needs it:

| Extra | For | Adds |
|---|---|---|
| `smart-turn` | The [end-of-turn check](../guides/cascaded.md#end-of-turn-check) (`PipecatSmartTurnDetector`) | `onnxruntime`, `transformers`, `huggingface-hub`, `numpy` |
| `vad` | `OpenAISTTProvider`, which runs Silero voice detection locally | `onnxruntime`, `huggingface-hub`, `numpy` |
| `hush` | The [Hush filter](../guides/audio-filters.md#hushfilter) | `huggingface-hub`, `numpy` |
| `all` | All of the above | |

```bash
pip install "voxchain[smart-turn]"
```

## Your first agent

You need an STT provider, a TTS provider, a LangGraph agent and a callback that plays audio. This example uses Deepgram for STT and TTS, and a Groq model for the agent (`pip install langchain-groq`):

```python
import asyncio
import os

from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

from voxchain import DeepgramSTTProvider, DeepgramTTSProvider, Output, PlayAudio, StopPlayback, VoxchainPipeline

stt = DeepgramSTTProvider(api_key=os.environ["DEEPGRAM_API_KEY"], sample_rate=16000)
tts = DeepgramTTSProvider(api_key=os.environ["DEEPGRAM_API_KEY"])
agent = create_agent(
    model=ChatGroq(model="openai/gpt-oss-120b"),
    tools=[],
    checkpointer=InMemorySaver(),  # (1)!
)


async def play(event: Output) -> None:
    match event:
        case PlayAudio(data=data):
            speaker.write(data)  # (2)!
        case StopPlayback():
            speaker.clear()  # (3)!


async def main() -> None:
    pipeline = VoxchainPipeline(stt, tts, agent, play, greeting="Hi! How can I help you?")
    await pipeline.run(microphone())  # (4)!


asyncio.run(main())
```

1. The memory of the agent. Without a checkpointer, the agent forgets each turn.
2. Raw PCM16 audio at `tts.sample_rate`. Play each chunk after the chunks before it.
3. A barge-in: the user interrupted. Stop playback now, and discard the audio in the queue.
4. Any async stream of PCM16 audio at `stt.sample_rate`: a microphone, a browser or a phone call.

`speaker` and `microphone()` are your audio output and input. The [examples](https://github.com/sachanayush47/voxchain/tree/master/examples) have complete versions for a local microphone, a browser and Twilio phone calls.

Next: [choose your setup](choose.md) for the recommended providers and settings.

## What the callback receives

| Event | Meaning |
|---|---|
| [`PlayAudio(data)`][voxchain.output.PlayAudio] | Play this PCM16 audio after the audio that is already in the queue. |
| [`StopPlayback()`][voxchain.output.StopPlayback] | The user interrupted the agent. Stop playback now and discard the queued audio. |
| [`ReplyFinished()`][voxchain.output.ReplyFinished] | The pipeline sent all the audio of the current reply. |
| [`StreamClosed(reason)`][voxchain.output.StreamClosed] | A provider lost its session permanently. The pipeline stops. |

The callback runs in its own task. It can wait for playback, and a barge-in does not wait for it.

!!! tip "Use headphones or echo cancellation"
    If the microphone hears the speaker, the agent hears itself and interrupts its own reply. Use headphones, or audio capture with echo cancellation (browsers have it).

## Logs

voxchain logs its lifecycle (connects, reconnects) at `INFO`, and the details of each turn (transcripts, replies, voice activity) at `DEBUG`:

```python
import logging

logging.getLogger("voxchain").setLevel(logging.DEBUG)
```
