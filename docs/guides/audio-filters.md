# Audio filters

Audio filters clean the microphone audio before any provider hears it. They work with both pipelines and with each provider.

!!! tip "Which filter?"
    With headphones or in a quiet room, use no filter. With noise, other people or a TV nearby, use `LoudnessGate` and then `HushFilter`. See [Which filters to use](#which-filters-to-use).

Words decide barge-in in the [cascaded pipeline](cascaded.md#barge-in). But background sound can still give transcripts, and then the agent hears words that the user did not say. A filter removes that sound before STT.

## Use filters

Give the filters as a list. The pipeline runs them one after another, in the order of the list:

```python
from voxchain.filters import HushFilter, LoudnessGate

pipeline = VoxchainPipeline(
    stt,
    tts,
    agent,
    play,
    audio_filters=[LoudnessGate(), HushFilter()],
)
```

`RealtimePipeline` takes the same `audio_filters` argument. The filters receive audio at `input_sample_rate`.

```
Microphone ──▶ Filter 1 ──▶ Filter 2 ──▶ … ──▶ Provider (STT or speech-to-speech)
```

[`FilterChain`][voxchain.filters.base.FilterChain] runs the list:

- The output of each filter is the input of the next filter.
- A filter can keep audio in a buffer and return nothing. Then the chain stops for that chunk.
- A `FilterChain` is also a filter, so you can put a chain in a list.

## The filters

| Filter | It removes | It needs |
|---|---|---|
| [`HushFilter`][voxchain.filters.hush.HushFilter] | Steady noise (fans, traffic) and other voices (a TV, a person across the room) | `pip install "voxchain[hush]"` |
| [`LoudnessGate`][voxchain.filters.loudness.LoudnessGate] | Audio much quieter than the voice of the user, for example a far voice | Nothing |

### HushFilter

[Hush](https://huggingface.co/weya-ai/hush) is an open-source (Apache 2.0) model that keeps only the main speaker. It is a version of DeepFilterNet3 that is trained to remove competing voices. It runs on CPU in real time and adds approximately 20 ms of delay.

Install the extra, and create the filter:

```bash
pip install "voxchain[hush]"
```

```python
from voxchain.filters import HushFilter

hush = HushFilter()
```

The first time, the filter downloads two files and keeps them for later:

- The native `weya_nc` library of the [Hush project](https://github.com/pulp-vision/Hush), approximately 10 to 15 MB. It comes from a [voxchain release](https://github.com/sachanayush47/voxchain/releases/tag/hush-libs-1), for macOS (Apple silicon or Intel), Linux (x86_64 or ARM) or Windows (x86_64).
- The model from Hugging Face, approximately 8 MB.

A GitHub workflow builds the library from the Hush source and checks that it removes noise. voxchain pins both files to one version and checks each download.

On another platform, build `weya_nc` from [`native/weya_nc_build`](https://github.com/pulp-vision/Hush/tree/main/native/weya_nc_build) with `cargo build --release`, and give its path as `library_path`. To use a local copy of the model, give `model_path`.

In a test with real speech and a streaming STT provider:

- Hush made a far voice 14 dB quieter than the user 23 dB quieter again. STT did not hear it. The `LoudnessGate` alone cannot remove a voice this loud.
- The voice of the user became only 1 dB quieter, and five short barge-in phrases ("Stop.", "Hold on.", "No, stop.") stayed complete.
- Hush used approximately 2 ms of CPU for each 100 ms of audio.
- A far voice only 8 dB quieter than the user stayed. Very loud background voices are a known limit of the model.
- After Hush removed a far voice, it made the next short word of the user weaker. A single "Stop." then became too short for the voice detection of the STT provider. With `LoudnessGate` before Hush, the word stayed.

### LoudnessGate

Sound becomes approximately 6 dB quieter each time the distance doubles. Thus the voice of the user near the microphone is louder than other voices in the room. The gate learns the level of the speech of the user. Then it silences audio that is more than `margin_db` (default 12 dB) below that level.

- The gate measures the level of the last `window_ms` (default 200 ms) of audio. Thus single loud syllables of a far voice do not open it.
- In a test with real speech, the gate removed a voice 18 dB quieter than the user (approximately 3 m against 40 cm). The words of the user stayed complete. A voice only 14 dB quieter passed, because it was inside the margin.
- The gate needs no model and almost no CPU.
- It replaces quiet audio with silence of the same length, so the timing does not change.
- It cannot remove a voice that is as loud as the user. For that, use `HushFilter`.
- A small `margin_db` can cut quiet sounds of the user. A large `margin_db` lets more far voices through.
- The level rises slowly at the start of speech, so the gate can cut the first tens of milliseconds of a word. If your STT loses first sounds, set `lookahead_ms=100`. This delays all audio by 100 ms.

## Which filters to use

- `HushFilter` removes steady noise and other voices, so it is the only denoiser that you need.
- Put `LoudnessGate` before `HushFilter`. Then Hush does not adapt to a far voice that the gate already removed. In a test, this order kept a short "Stop." of the user, and the other orders lost it.
- Test the filters with your STT provider and with real speech. A filter changes the audio, and a short word such as "stop" can then fall below the voice detection of the provider.
- Some STT models are less accurate with denoised audio, because the vendor trained them on noisy audio. Measure with your provider before you turn on a denoiser.
- Use headphones, or audio capture with echo cancellation. A filter does not remove the voice of the agent from the speakers.

Some providers also have their own settings against noise. For example, `OpenAISTTProvider` has `vad_min_volume_db`, Sarvam STT has `threshold` (the sensitivity of its VAD), and `OpenAIRealtimeProvider` has `noise_reduction`. These settings work only with that provider.

## Write a filter

Implement [`AudioFilter`][voxchain.filters.base.AudioFilter]. It has one method:

```python
class MyFilter:
    def process(self, pcm: bytes) -> bytes:
        """Receive PCM16 audio and return PCM16 audio."""
        ...
```

The output can be shorter or longer than the input, because a filter can keep audio in a buffer. Return `b""` while the buffer fills.
