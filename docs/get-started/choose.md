# Choose your setup

Start with the row marked <span class="vx-badge">Recommended</span> in each table. Use another row only when it describes your case better.

!!! note "Where the numbers come from"
    The latencies on this page come from single test runs of the voxchain providers, on one machine in India, with short English sentences. Use them to compare the vendors. Measure your own setup with the [session report](../guides/session-report.md).

## Pipeline

| | Use it when |
|---|---|
| **[`VoxchainPipeline`](../guides/cascaded.md)** <span class="vx-badge">Recommended</span> | You have a LangGraph agent, or you want to choose the STT, the LLM and the TTS. All the features of voxchain work here: word-based barge-in, Smart Turn, agent memory after a barge-in and the session report. |
| [`RealtimePipeline`](../guides/speech-to-speech.md) | You want one OpenAI Realtime model that hears and speaks, and you do not need a LangGraph agent. |

## STT

| Your case | Use | Why |
|---|---|---|
| **English, the fastest turns** <span class="vx-badge">Recommended</span> | `DeepgramSTTProvider` | Deepgram reports speech start after about 0.3 s, and the final transcript came 0.6 to 1 s after the speech stopped. |
| **Indian languages or Hinglish** <span class="vx-badge">Recommended</span> | `SarvamSTTProvider` | `saaras:v4` covers 20+ Indian languages with `language_code="auto"`. It reports speech start after about 0.3 s and sends partial transcripts. |
| Azure, or a self-hosted model | `OpenAISTTProvider` with `url=` | It connects to each server with the OpenAI protocol. A local VAD finds the speech, so the server is not billed for silence. |
| You already use ElevenLabs | `ElevenLabsSTTProvider` | The transcripts are accurate, but ElevenLabs sends no speech events. The provider learns that speech started from the first partial transcript, which came up to 2 s late. Barge-in is then slower. |

Set `include_partials=True` with each provider that sends partial transcripts. Then a barge-in can act in the middle of a sentence and not only after a pause.

## TTS

| Your case | Use | Why |
|---|---|---|
| **The fastest first word** <span class="vx-badge">Recommended</span> | `ElevenLabsTTSProvider` | `eleven_flash_v2_5` sent the first audio 0.19 s after the first sentence. |
| One vendor for STT and TTS | `DeepgramTTSProvider` | Aura-2 sent the first audio after 0.41 s. One API key covers STT and TTS. |
| Indian voices | `SarvamTTSProvider` | `bulbul` voices in 11 languages of India, English included. |
| OpenAI voices | `OpenAITTSProvider` | It uses a speech-to-speech model as TTS, which is slower: about 0.9 s to the first audio in a real call. |

You can mix vendors, for example `DeepgramSTTProvider` with `ElevenLabsTTSProvider`.

## LLM

The LLM is usually the slowest part of a turn, so it sets most of the latency that the user feels.

- Choose a model with a fast first token. The agent speaks each sentence as soon as the model writes it.
- Keep the system prompt short, and ask for short spoken replies: one to three sentences, with no markdown.
- Each tool call adds one more LLM call before the reply. Give the agent only the tools that it needs.

## Turn-taking

| Setting | Recommendation |
|---|---|
| Silence that ends a turn | 500 to 700 ms. More makes each reply later by the same time. For example, 1000 ms of silence added about 1 s to each reply in a real call. |
| `end_of_turn` | Add [`PipecatSmartTurnDetector`](../guides/cascaded.md#end-of-turn-check) if users pause in the middle of a sentence, for example in interviews or on phone calls. It takes tens of milliseconds for each check. |
| `interrupt_min_words` | Keep the default (3). Noise and "uh-huh" then do not stop the agent. |
| `greeting` | Give one. The user hears the agent at once, and the user cannot interrupt it. |

## Background noise

| Where the user is | Use |
|---|---|
| Headphones, or a quiet room | No filter |
| Noise, other people or a TV nearby | `LoudnessGate` + `HushFilter` |
| In a browser | The echo cancellation of the browser (`echoCancellation: true`), and a filter from the rows above if necessary |

Put `LoudnessGate` first. Test each filter with your STT provider: some STT models are less accurate with denoised audio. See [Audio filters](../guides/audio-filters.md).

## Recommended starting points

=== "English agent"

    ```python
    stt = DeepgramSTTProvider(api_key=DEEPGRAM_KEY, sample_rate=16000, include_partials=True)
    tts = ElevenLabsTTSProvider(api_key=ELEVENLABS_KEY, voice_id=VOICE_ID)
    pipeline = VoxchainPipeline(
        stt,
        tts,
        agent,
        play,
        greeting="Hi! How can I help you?",
        end_of_turn=PipecatSmartTurnDetector(sample_rate=16000),
    )
    ```

=== "Indian languages"

    ```python
    stt = SarvamSTTProvider(api_key=SARVAM_KEY, language_code="auto", include_partials=True)
    tts = SarvamTTSProvider(api_key=SARVAM_KEY, speaker="priya", language_code="hi-IN")
    pipeline = VoxchainPipeline(
        stt,
        tts,
        agent,
        play,
        greeting="नमस्ते! मैं आपकी कैसे मदद कर सकती हूँ?",
        end_of_turn=PipecatSmartTurnDetector(sample_rate=16000),
    )
    ```

=== "Phone calls"

    ```python
    # Phone audio is 8 kHz. Most vendors take and give 8 kHz directly.
    stt = DeepgramSTTProvider(api_key=DEEPGRAM_KEY, sample_rate=8000, include_partials=True)
    tts = DeepgramTTSProvider(api_key=DEEPGRAM_KEY, sample_rate=8000)
    pipeline = VoxchainPipeline(
        stt,
        tts,
        agent,
        play,
        greeting="Hello, thanks for calling.",
        end_of_turn=PipecatSmartTurnDetector(sample_rate=8000),
        end_of_turn_timeout=3.0,  # Callers pause more
    )
    ```

    See [Example 3](https://github.com/sachanayush47/voxchain/tree/master/examples/3_twilio) for the Twilio server.
