"""A voice agent in the browser: the page streams the microphone to this server over a WebSocket and plays the replies.

Run: uv run -m examples.2_web --provider deepgram   (or sarvam, openai, elevenlabs), then open http://localhost:8000

The WebSocket carries two kinds of message in each direction:

- Binary frames: PCM16 audio. The browser sends 16 kHz microphone audio. The server sends the agent audio at the
  rate that the first message gives.
- Text frames: JSON control messages from the server: ``start`` (the agent audio rate), ``stop`` (a barge-in:
  discard the queued audio), ``reply_finished`` and ``closed``.
"""

import argparse
import logging
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from starlette.websockets import WebSocketDisconnect

from examples.shared import PROVIDERS, assistant, providers, setup
from voxchain import Output, PlayAudio, ReplyFinished, StopPlayback, StreamClosed, VoxchainPipeline

logger = logging.getLogger(__name__)

BROWSER_RATE = 16000
PAGE = Path(__file__).parent / "static" / "index.html"

app = FastAPI()
app.state.provider = "deepgram"


@app.get("/")
async def page() -> FileResponse:
    """The web page of the agent."""
    return FileResponse(PAGE)


@app.websocket("/ws")
async def conversation(ws: WebSocket) -> None:
    """Run one conversation for the life of the WebSocket."""
    await ws.accept()
    stt, tts = providers(app.state.provider, input_rate=BROWSER_RATE)
    await ws.send_json({"type": "start", "sample_rate": tts.sample_rate})

    async def send(event: Output) -> None:
        match event:
            case PlayAudio(data=data):
                await ws.send_bytes(data)
            case StopPlayback():
                await ws.send_json({"type": "stop"})
            case ReplyFinished():
                await ws.send_json({"type": "reply_finished"})
            case StreamClosed(reason=reason):
                await ws.send_json({"type": "closed", "reason": reason})

    async def microphone() -> AsyncIterator[bytes]:
        try:
            while True:
                message = await ws.receive()
                if message["type"] == "websocket.disconnect":
                    return
                if audio := message.get("bytes"):
                    yield audio
        except WebSocketDisconnect:
            return

    pipeline = VoxchainPipeline(
        stt, tts, assistant(), send, thread_id=str(uuid.uuid4()), greeting="Hi! How can I help you today?"
    )
    await pipeline.run(microphone())


def main() -> None:
    """Read the command line and start the server."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=PROVIDERS, default="deepgram")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    setup()
    app.state.provider = args.provider
    logger.info(f"Web example: Open http://localhost:{args.port} and press Start")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
