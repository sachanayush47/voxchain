# Example 0: Quickstart

The smallest voice agent. You talk into your microphone, a LangGraph agent answers, and you hear the reply on your speaker. Talk over the agent to interrupt it.

```bash
uv run -m examples.0_quickstart --provider deepgram   # Or sarvam, openai, elevenlabs
```

It needs `GROQ_API_KEY` and the key of the vendor. See the [examples README](../README.md).

## How it works

```python
stt, tts = providers(provider, input_rate=MIC_RATE)
with Speaker(tts.sample_rate) as speaker:
    pipeline = VoxchainPipeline(stt, tts, assistant(), speaker.play, greeting="Hi! How can I help you today?")
    await pipeline.run(microphone())
```

- `providers()` makes the STT and TTS providers of one vendor.
- `assistant()` is a normal LangGraph agent (`create_agent`) with one tool and a memory. Use your own agent here.
- `speaker.play` receives the output events of the pipeline: it plays `PlayAudio` and clears its queue at `StopPlayback` (a barge-in).
- `microphone()` yields 100 ms chunks of 16 kHz PCM16 audio. `pipeline.run()` continues until the audio stops or you press Ctrl+C.
