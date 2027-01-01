# Example 3: Phone calls with Twilio

The pet clinic graph of [Example 1](../1_agent_with_tools/) on real phone calls, through [Twilio Media Streams](https://www.twilio.com/docs/voice/media-streams).

```bash
uv run -m examples.3_twilio --provider deepgram   # Or sarvam, openai, elevenlabs
```

It needs `GROQ_API_KEY` and the key of the vendor. See the [examples README](../README.md).

## Setup

1. Start the server (port 8000).
2. Give it a public HTTPS address, for example with [ngrok](https://ngrok.com): `ngrok http 8000`.
3. In the Twilio console, open your phone number. Under **A call comes in**, set the webhook to `https://<your ngrok host>/voice` (HTTP POST).
4. Call the number.

## How it works

1. Twilio calls `/voice`. The server answers with TwiML that connects the call to the WebSocket `/media`.
2. Twilio sends `connected`, then `start` (with the `streamSid`), then the audio of the caller as `media` messages: 8 kHz mu-law, base64.
3. The server converts each `media` message to PCM16 ([`ulaw.py`](ulaw.py)) and gives it to the pipeline.
4. The pipeline callback converts the agent audio to 8 kHz mu-law and sends it to Twilio as `media` messages:
   - Most vendors synthesize at 8 kHz directly. OpenAI gives only 24 kHz, so its audio goes through a `PCM16Resampler`.
   - At a barge-in (`StopPlayback`), the server sends `clear`, and Twilio discards the audio in its queue.
5. When the agent calls `end_call`, the server sends a `mark` after the goodbye. Twilio sends the mark back when that audio played. Then the server closes the stream, and Twilio ends the call.

Phone networks delay the audio a little. voxchain calculates what the caller heard from the time that it sent each chunk. Thus after a barge-in, the agent memory can keep a few more words than the caller heard.
