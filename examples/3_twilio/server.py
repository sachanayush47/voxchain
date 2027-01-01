"""The pet clinic agent of Example 1 on real phone calls, through Twilio Media Streams.

Run: uv run -m examples.3_twilio --provider deepgram   (or sarvam, openai, elevenlabs)

Twilio sends the audio of the caller over a WebSocket as 8 kHz mu-law, and plays the audio that the server sends back
in the same format. The server converts between mu-law and the PCM16 of voxchain. See the README for the setup.
"""

import argparse
import base64
import importlib
import logging
import uuid
from collections.abc import AsyncIterator

import uvicorn
from fastapi import FastAPI, Request, Response, WebSocket
from starlette.websockets import WebSocketDisconnect

from examples.shared import PROVIDERS, providers, setup
from voxchain import Output, PipecatSmartTurnDetector, PlayAudio, ReplyFinished, StopPlayback, VoxchainPipeline
from voxchain.audio import PCM16Resampler

from .ulaw import pcm16_to_ulaw, ulaw_to_pcm16

# The graph of Example 1. An import statement cannot name a module that starts with a digit.
clinic = importlib.import_module("examples.1_agent_with_tools.graph")

logger = logging.getLogger(__name__)

PHONE_RATE = 8000  # Twilio streams 8 kHz mu-law in both directions
GOODBYE = "goodbye"  # The name of the mark that follows the last reply. Twilio echoes it when that audio played

app = FastAPI()
app.state.provider = "deepgram"


@app.post("/voice")
async def voice(request: Request) -> Response:
    """The webhook of the phone number: tell Twilio to stream the call to the WebSocket below."""
    twiml = f'<Response><Connect><Stream url="wss://{request.headers["host"]}/media"/></Connect></Response>'
    return Response(twiml, media_type="application/xml")


@app.websocket("/media")
async def media(ws: WebSocket) -> None:
    """Run the agent for one call, for the life of the Twilio media stream."""
    await ws.accept()
    # Twilio sends "connected" and then "start", which has the ID that each message back to Twilio needs
    stream_sid = ""
    async for message in ws.iter_json():
        if message.get("event") == "start":
            stream_sid = message["start"]["streamSid"]
            break
    goodbye = False

    def on_end() -> None:
        nonlocal goodbye
        goodbye = True

    stt, tts = providers(app.state.provider, input_rate=PHONE_RATE, output_rate=PHONE_RATE)
    # Most vendors synthesize at 8 kHz. OpenAI gives 24 kHz only, so its audio needs a resampler.
    resampler = PCM16Resampler(tts.sample_rate, PHONE_RATE) if tts.sample_rate != PHONE_RATE else None

    async def caller_audio() -> AsyncIterator[bytes]:
        try:
            async for message in ws.iter_json():
                match message.get("event"):
                    case "media":
                        yield ulaw_to_pcm16(base64.b64decode(message["media"]["payload"]))
                    case "mark" if message["mark"].get("name") == GOODBYE:
                        return  # The goodbye played, so the call ends
                    case "stop":
                        return  # The caller hung up
        except WebSocketDisconnect:
            return

    async def send(event: Output) -> None:
        match event:
            case PlayAudio(data=pcm):
                pcm = resampler.process(pcm) if resampler else pcm
                payload = base64.b64encode(pcm16_to_ulaw(pcm)).decode()
                await ws.send_json({"event": "media", "streamSid": stream_sid, "media": {"payload": payload}})
            case StopPlayback():
                await ws.send_json({"event": "clear", "streamSid": stream_sid})  # Twilio discards its queued audio
            case ReplyFinished() if goodbye:
                await ws.send_json({"event": "mark", "streamSid": stream_sid, "mark": {"name": GOODBYE}})

    pipeline = VoxchainPipeline(
        stt,
        tts,
        clinic.clinic_graph(on_end),
        send,
        thread_id=str(uuid.uuid4()),
        greeting=clinic.GREETING,
        end_of_turn=PipecatSmartTurnDetector(sample_rate=PHONE_RATE),
        end_of_turn_timeout=2.0,
    )
    await pipeline.run(caller_audio())
    await ws.close()  # When the stream closes, the TwiML ends and Twilio hangs up


def main() -> None:
    """Read the command line and start the server."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", choices=PROVIDERS, default="deepgram")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    setup()
    app.state.provider = args.provider
    logger.info(f"Twilio example: Listening on port {args.port}. Set the number webhook to https://<public host>/voice")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
