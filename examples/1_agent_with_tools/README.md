# Example 1: A multi-agent graph

The phone line of a pet clinic, built as a LangGraph `StateGraph`. A reception agent answers the call, and a booking agent books the appointment. The agents hand off the call to each other. Speak to it through your microphone, for example: "I want to book a check-up for my dog Bruno on Tuesday."

```bash
uv run -m examples.1_agent_with_tools --provider deepgram   # Or sarvam, openai, elevenlabs
```

It needs `GROQ_API_KEY` and the key of the vendor. See the [examples README](../README.md).

## The graph

```
START ──▶ the active agent ──▶ reception ──┐      ┌──▶ END (wait for the caller)
                           └─▶ booking  ──┴──────┤
                                                 └──▶ tools ──▶ the active agent
```

[`graph.py`](graph.py) builds it with explicit nodes and edges:

- **State:** `CallState` has the messages of the call, and `active`: the agent that talks to the caller now.
- **Nodes:**
  - `reception` answers questions about the clinic (the `clinic_info` tool).
  - `booking` finds free times and books them (`find_free_slots`, `book_appointment`).
  - `tools` runs the tool calls of both agents (a `ToolNode`).
- **Edges:** `START` goes to the active agent. An agent goes to `tools` if it called a tool, and to `END` if it replied. `tools` goes back to the active agent.
- **Handoffs:** `transfer_to_booking` and `transfer_to_reception` are tools that return a LangGraph `Command`. The command changes `active`, so the next step goes to the other agent, and the new agent speaks next.
- **The end of the call:** `end_call` marks the call as over. After the goodbye plays (`ReplyFinished`), the microphone stops and the call ends.

voxchain needs nothing special for a graph. It streams the text that each agent node writes, and it never speaks tool calls or tool results. After a barge-in, it corrects the memory of the graph to the part of the reply that the caller heard.

## The voxchain settings

[`main.py`](main.py) shows the settings that a real voice agent uses:

- **Memory:** the graph has a checkpointer, and the pipeline gives each call its own `thread_id`.
- **A greeting** that the caller cannot interrupt.
- `PipecatSmartTurnDetector` holds a transcript that sounds incomplete ("my dog is... um") for a maximum of `end_of_turn_timeout` seconds.
- `interrupt_min_words=3`: while the agent speaks, only 3 words or a stop word interrupt it. Noise and "uh-huh" do not.
- `LoudnessGate` silences voices far from the microphone.
- **The report of the call:** at the end, the example logs the transcript and the latency of each turn. It saves `report.json` and a stereo recording (`conversation.wav`: the caller on the left, the agent on the right) in `sessions/`.

[Example 3](../3_twilio/) uses the same graph on real phone calls.
