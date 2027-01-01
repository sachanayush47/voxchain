# Providers

Each provider takes keyword arguments. This page shows the settings that people usually change. The API reference has the full list, and `extra_params` sends any other vendor setting.

!!! tip "Which provider?"
    See [Choose your setup](../get-started/choose.md): Deepgram STT for English, Sarvam for Indian languages, and ElevenLabs TTS for the fastest first word.

| Provider | Kind | Vendor model |
|---|---|---|
| [`SarvamSTTProvider`][voxchain.stt.sarvam.SarvamSTTProvider] | STT | `saaras:v4` |
| [`SarvamTTSProvider`][voxchain.tts.sarvam.SarvamTTSProvider] | TTS | `bulbul` |
| [`OpenAISTTProvider`][voxchain.stt.openai.OpenAISTTProvider] | STT | `gpt-live-transcribe` |
| [`OpenAITTSProvider`][voxchain.tts.openai.OpenAITTSProvider] | TTS | `gpt-realtime-2.1-mini` |
| [`OpenAIRealtimeProvider`][voxchain.realtime.openai.OpenAIRealtimeProvider] | Speech-to-speech | `gpt-realtime-2.1` |
| [`ElevenLabsSTTProvider`][voxchain.stt.elevenlabs.ElevenLabsSTTProvider] | STT | `scribe_v2_realtime` |
| [`ElevenLabsTTSProvider`][voxchain.tts.elevenlabs.ElevenLabsTTSProvider] | TTS | `eleven_flash_v2_5` |
| [`DeepgramSTTProvider`][voxchain.stt.deepgram.DeepgramSTTProvider] | STT | `nova-3` |
| [`DeepgramTTSProvider`][voxchain.tts.deepgram.DeepgramTTSProvider] | TTS | `aura-2-thalia-en` |

All providers reconnect automatically when they lose their connection (5 attempts). Your callback receives `StreamClosed` only if all attempts fail. If the vendor rejects the session for a cause that a reconnect cannot fix (a bad API key, no credits, a bad parameter), the provider stops immediately and does not try again.

## SarvamSTTProvider

Uses the Sarvam realtime stream with `saaras:v4`. The Sarvam VAD reports when speech starts and stops, and these events control barge-in.

- `model` (`"saaras:v4"`), `mode` (`"transcribe"`, `"translate"`, `"codemix"` and others; it applies to the final transcript only), `language_code` (`"auto"` detects the language).
- `sample_rate`: 8000 or 16000. `stream_type` (`"fast"`, the default, gives partial transcripts with the lowest latency). `include_partials=True` passes the partial transcripts to the pipeline.
- `silence_duration_ms` (default 500) is the silence that ends a segment. `threshold`, `min_speech_duration_ms` and `prefix_padding_ms` tune the Sarvam VAD. `prompt` and `keyterms` make the transcript more accurate.
- `extra_params` sends all other Sarvam parameters without change. See [all Sarvam parameters](https://docs.sarvam.ai/api-reference/speech-to-text/transcribe/realtime/ws).
- The realtime stream does not take the legacy codes: use `"auto"`, not `"unknown"`, and `"or-IN"` for Odia, not `"od-IN"`. The provider stops with an error that names the replacement.

## SarvamTTSProvider

Uses the Sarvam `bulbul` voices and streams them as raw PCM16.

- `speaker` (required, and it must belong to the model), `language_code`, `model` (`"bulbul:v3"`).
- `sample_rate`: 8000, 16000, 22050 or 24000.
- `pace`, `pitch`, `loudness`, `temperature` and `dict_id` (a pronunciation dictionary). The socket takes `bulbul:v3` and `bulbul:v4-flash`, and both models accept all of these options. If you do not set an option, Sarvam uses its default.
- Sarvam closes an idle socket after 60 seconds, so the provider sends a ping every 30 seconds.
- Sarvam cannot cancel synthesis on a socket. Thus, at a barge-in, the provider replaces the socket and discards all audio that the old socket still sends.

## OpenAISTTProvider

Uses OpenAI realtime transcription (`gpt-live-transcribe`). It needs the `vad` extra (`pip install "voxchain[vad]"`).

- The current OpenAI transcription models have no server-side turn detection. Thus a local Silero VAD decides when speech starts and stops. The provider streams only speech, so OpenAI does not bill you for silence.
- `languages`, `keywords` (terms to recognize), `prompt`.
- `vad_threshold` (default 0.7), `vad_start_ms` and `vad_stop_ms` tune turn detection. Increase `vad_start_ms` if coughs cause a barge-in.
- `vad_min_volume_db` (default -50 dBFS) ignores audio quieter than this level, for example a TV or music in the room. Set `None` to turn it off.
- `noise_reduction` (`"near_field"` or `"far_field"`) makes OpenAI remove noise before it transcribes.
- Transcripts always arrive in the order of speech.

## OpenAITTSProvider

Reads text aloud with `gpt-realtime-2.1-mini`. OpenAI names this model as the replacement for its retired TTS models (`tts-1` and `gpt-4o-mini-tts` will shut down on 2027-01-06).

- `voice` (OpenAI recommends `"marin"` or `"cedar"`), `instructions` (tone and pace), `speed`.
- A realtime model has no "speak this text" call. Thus the provider tells the model to read the text word for word. With `verify_transcript=True` (the default), the provider logs a paraphrase as a warning.

## ElevenLabsSTTProvider

Uses ElevenLabs Scribe realtime transcription. The VAD of ElevenLabs decides when a segment ends.

- ElevenLabs sends no voice activity events. Thus the provider reports `SpeechStarted` at the first words of a segment, and `SpeechStopped` when ElevenLabs commits the segment. A barge-in thus comes with the first words, not with the first sound. ElevenLabs can send its first partial transcript a second or more after the speech starts, so a barge-in comes later than with a provider that reports voice activity.
- `model` (`"scribe_v2_realtime"`), `language_code` (`None` detects the language automatically), `keyterms` (terms to recognize), `filter_background_audio=True` (ElevenLabs removes background noise before it transcribes).
- `vad_silence_threshold_secs` (default 0.5) is the silence that ends a segment. `vad_threshold`, `min_speech_duration_ms` and `min_silence_duration_ms` tune the VAD of ElevenLabs.
- `sample_rate`: 8000, 16000, 22050, 24000, 44100 or 48000. ElevenLabs bills all audio that it receives, silence too.
- `extra_params` sends other ElevenLabs connection parameters without change, for example `{"no_verbatim": True}`. See [all ElevenLabs STT parameters](https://elevenlabs.io/docs/api-reference/speech-to-text/v-1-speech-to-text-realtime). Some parameters (for example `diarize`) make ElevenLabs send messages that the provider does not use.
- `include_partials=True` gives partial transcripts, so that a barge-in comes before the end of the segment.

## ElevenLabsTTSProvider

Uses the ElevenLabs voices on the multi-context websocket, and streams them as raw PCM16.

- `voice_id` (required), `model` (`"eleven_flash_v2_5"`, the low-latency model), `language_code`.
- `sample_rate`: 8000, 16000, 22050, 24000 or 44100.
- `stability`, `similarity_boost`, `style`, `speed`, `use_speaker_boost`. If you do not set an option, the stored settings of the voice apply.
- Each reply gets its own context on one socket. At a barge-in, the provider closes the context and discards the audio that ElevenLabs still sends for it.
- If the account cannot use the voice, ElevenLabs sends no audio and no error. For example, a free account cannot use the voices of the voice library on the API. The provider then logs a warning.
- Eleven v3 and v4 use another socket (Text to Dialogue), so they do not work with this provider. `eleven_turbo_v2_5` is deprecated: use `eleven_flash_v2_5`.
- `extra_params` sends other parameters of the socket URL without change, for example `{"seed": 42}`. See [all ElevenLabs TTS parameters](https://elevenlabs.io/docs/api-reference/text-to-speech/v-1-text-to-speech-voice-id-multi-stream-input).

`host` selects a regional server, for example `wss://api.eu.residency.elevenlabs.io`. This applies to both ElevenLabs providers.

## DeepgramSTTProvider

Uses Deepgram live transcription with `nova-3`.

- The VAD of Deepgram reports when speech starts (`SpeechStarted`). Deepgram finalizes the transcript in pieces, and the provider joins them into one `FinalTranscript` when Deepgram detects the end of speech (`speech_final`). `UtteranceEnd` ends the turn if that does not come.
- `model` (`"nova-3"`), `language` (`"en"`; `"multi"` on nova-3 for several languages), `keyterms` (terms to recognize), `smart_format` (default `True`: punctuation, numbers and dates).
- `endpointing` (default 500 ms) is the silence that ends speech. `utterance_end_ms` (default 1000, the minimum) is the longer gap for `UtteranceEnd`. `include_partials=True` gives partial transcripts.
- `extra_params` sends other Deepgram parameters without change, for example `{"filler_words": True}`. See [all Deepgram STT parameters](https://developers.deepgram.com/reference/speech-to-text/listen-streaming).

## DeepgramTTSProvider

Uses the Deepgram Aura-2 voices, and streams them as raw PCM16.

- `voice` (`"aura-2-thalia-en"`; Aura-2 has voices in English, Spanish, German, French, Dutch, Italian and Japanese), `speed` (0.7 to 1.5).
- `sample_rate`: 8000, 16000, 24000, 32000 or 48000.
- Deepgram starts on each sentence at once, and the provider asks for the end of the reply with one `Flush`. Deepgram takes a maximum of 20 flushes in a minute, so this keeps far below that limit.
- At a barge-in, the provider sends `Clear` and discards all audio until Deepgram confirms it. Deepgram ends a socket after 60 minutes, so the provider replaces an idle socket before that.
- `extra_params` sends other Deepgram parameters without change, for example `{"mip_opt_out": True}`. See [all Deepgram TTS parameters](https://developers.deepgram.com/reference/text-to-speech/speak-streaming).

## OpenAIRealtimeProvider

See [Speech-to-speech](speech-to-speech.md#settings).

## Other servers with the OpenAI protocol

`OpenAISTTProvider`, `OpenAITTSProvider` and `OpenAIRealtimeProvider` can connect to each server that uses the OpenAI Realtime protocol. Examples are Azure OpenAI and a self-hosted model. Set `url` to the address of the server:

```python
OpenAIRealtimeProvider(
    api_key=AZURE_KEY,
    url="wss://<resource>.openai.azure.com/openai/v1/realtime",
    model="<deployment-name>",
)
```

- The provider sends `api_key` as a Bearer token. A server without a key needs no `api_key`.
- If a server needs a different login, send it in `headers`, for example `headers={"X-API-Key": key}`.
- The provider adds `model=...` (or `intent=transcription` for STT) to the query of `url`. A value that is already in `url` wins.
- The provider sends `session.update` immediately. It accepts `session.updated` or `transcription_session.updated` as the confirmation, so a server that sends no `session.created` also works.

The server must obey these conditions:

- It uses the event names of the GA protocol, for example `response.output_audio.delta`. A server with the beta names (`response.audio.delta`) connects, but no audio comes through.
- It takes and sends PCM16 audio at 24 kHz.
- For `OpenAIRealtimeProvider`, it supports truncate and delete of conversation items (for barge-in) and input transcription (for a reconnect).
- It accepts the settings that the provider sends. Some defaults are specific to OpenAI: `voice="marin"`, `turn_detection="semantic_vad"` and `transcription_model="gpt-transcribe"`. If the server rejects one, the connect fails with the error of the server. Change the setting, for example `turn_detection="server_vad"`.
