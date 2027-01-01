# Examples

Each example is a folder that you can run. Each one shows a real use of voxchain, and each one works with Sarvam, OpenAI, ElevenLabs or Deepgram for STT and TTS (`--provider`).

| Example | What it shows |
|---|---|
| [Example 0: Quickstart](0_quickstart/) | The smallest voice agent: your microphone, your speaker, and a LangGraph agent. About 30 lines. |
| [Example 1: A multi-agent graph](1_agent_with_tools/) | The phone line of a pet clinic as a LangGraph `StateGraph`: a reception agent and a booking agent with nodes, edges, tools and handoffs. Also memory, a greeting, an end-call tool, Smart Turn, the barge-in settings and the report of the call. |
| [Example 2: Web app](2_web/) | A voice agent in the browser: a FastAPI server and one web page, with the audio on a WebSocket. |
| [Example 3: Phone calls](3_twilio/) | The graph of Example 1 on real phone calls through Twilio, with the conversion to and from phone audio (mu-law). |

[`shared/`](shared/) has the small helpers that the examples use: the providers by vendor name, the LLM, the microphone and the speaker. If you copy an example into your own project, copy `shared/` too, or use your own code for these parts.

## Setup

1. Install the dev dependencies from the repo root: `uv sync`.
2. Put the API keys in a `.env` file at the repo root. Each example needs `GROQ_API_KEY` (for the LLM) and the key of the vendor that you use:

   ```
   GROQ_API_KEY=...
   DEEPGRAM_API_KEY=...       # --provider deepgram (the default)
   SARVAM_API_KEY=...         # --provider sarvam
   OPENAI_API_KEY=...         # --provider openai
   ELEVENLABS_API_KEY=...     # --provider elevenlabs
   ELEVENLABS_VOICE_ID=...    # A voice from your ElevenLabs voice library
   ```

3. Run an example as a module from the repo root:

   ```bash
   uv run -m examples.0_quickstart --provider deepgram
   uv run -m examples.1_agent_with_tools
   uv run -m examples.2_web
   uv run -m examples.3_twilio
   ```

Use headphones with the microphone examples. If you do not, the agent hears itself and interrupts its own reply. The browser example removes the echo itself.

The examples use `openai/gpt-oss-120b` on Groq through `examples/shared/llm.py`. A free Groq account allows 100 requests a day for this model, and Example 1 uses two or three requests for each turn of the caller. To use another LLM, change `chat_model()` to return any LangChain chat model.
