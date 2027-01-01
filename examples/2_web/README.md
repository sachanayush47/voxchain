# Example 2: Web app

A voice agent in the browser. A FastAPI server runs the pipeline, and one web page sends the microphone audio and plays the replies.

```bash
uv run -m examples.2_web --provider deepgram   # Or sarvam, openai, elevenlabs
```

Then open <http://localhost:8000>, press **Start** and allow the microphone. It needs `GROQ_API_KEY` and the key of the vendor. See the [examples README](../README.md).

## How it works

The page and the server use one WebSocket (`/ws`) for each conversation:

| Direction | Message | Meaning |
|---|---|---|
| Browser to server | Binary frame | 100 ms of microphone audio, PCM16 at 16 kHz |
| Server to browser | `{"type": "start", "sample_rate": 24000}` | The rate of the agent audio |
| Server to browser | Binary frame | Agent audio, PCM16 at that rate |
| Server to browser | `{"type": "stop"}` | A barge-in: stop the audio and discard the queue |
| Server to browser | `{"type": "reply_finished"}` / `{"type": "closed", ...}` | The state of the conversation |

- [`server.py`](server.py) makes new providers and a new agent for each WebSocket, because a provider holds one session. The pipeline callback sends the output events to the browser.
- [`static/index.html`](static/index.html) captures the microphone with an `AudioWorklet` and converts it to 16 kHz PCM16. The browser echo cancellation removes the agent voice, so the agent does not hear itself. The page plays the agent audio in order, with no gaps, and stops all of it at a `stop` message.

To put the page on a server, serve it over HTTPS: browsers give the microphone only to secure pages (or `localhost`).
