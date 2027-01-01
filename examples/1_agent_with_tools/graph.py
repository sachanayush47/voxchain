"""The phone line of a pet clinic as a LangGraph graph: a reception agent and a booking agent that hand off the call.

    START ──▶ route to the active agent ──▶ reception ──┐      ┌──▶ END (the agent waits for the caller)
                                        └─▶ booking  ──┴──────┤
                                                              └──▶ tools ──▶ route to the active agent

- ``reception`` greets the caller and answers questions about the clinic. It hands off to ``booking`` for appointments.
- ``booking`` finds free times and books them. It hands back to ``reception`` for other questions.
- ``tools`` runs the tool calls of both agents. A handoff tool changes ``active``, the agent that owns the call.

voxchain speaks the text of both agents. Tool calls and tool results are never spoken.
"""

from collections.abc import Callable
from typing import Annotated, Literal

from langchain_core.messages import SystemMessage, ToolMessage
from langchain_core.tools import InjectedToolCallId, tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.types import Command

from examples.shared import chat_model

Agent = Literal["reception", "booking"]

CLINIC = "Happy Paws Clinic"
GREETING = f"Hello, this is {CLINIC}. How can I help you and your pet today?"
STYLE = """You are on a phone call. Your replies are spoken aloud: answer in one or two short sentences, and never use
markdown, lists or emojis. Say times as a person says them, for example "four in the afternoon"."""

RECEPTION = f"""You are the receptionist of {CLINIC}, a veterinary clinic.
{STYLE}
Answer questions about the clinic with clinic_info. If the caller wants an appointment, call transfer_to_booking
without a reply of your own. Call end_call only when the caller says that they need nothing more: say a short
goodbye in the same reply."""

BOOKING = f"""You book appointments at {CLINIC}. The receptionist gave the call to you.
{STYLE}
1. Ask for the name of the owner, the name of the pet and the reason for the visit, one question at a time.
2. Call find_free_slots for the day that the caller wants. Offer at most three of the free times, then stop and
   wait for the caller to choose. Never invent times, and never choose a time for the caller. The caller can
   choose any time that find_free_slots gave, also a time that you did not offer.
3. After the caller chooses a time, call book_appointment one time. Then confirm the booking in one sentence and
   ask if they need anything else.
If the caller asks about something else, call transfer_to_reception without a reply of your own.
Call end_call only when the caller says that they need nothing more: say a short goodbye in the same reply."""

# The free times of each weekday. A real agent reads them from the calendar of the clinic.
OPENING_TIMES = ["10:00 AM", "11:30 AM", "2:00 PM", "4:00 PM", "5:30 PM"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday"]


class CallState(MessagesState):
    """The conversation, and the agent that talks to the caller now."""

    active: Agent


def handoff(target: Agent, description: str):
    """Return a tool that gives the call to ``target``."""

    @tool(f"transfer_to_{target}", description=description)
    def transfer(tool_call_id: Annotated[str, InjectedToolCallId]) -> Command:
        result = ToolMessage(f"The {target} agent has the call now.", tool_call_id=tool_call_id)
        return Command(update={"active": target, "messages": [result]})

    return transfer


def clinic_graph(on_end: Callable[[], None]):
    """Return the graph for one call. ``on_end`` runs when an agent decides that the call is over."""
    booked: set[tuple[str, str]] = set()

    @tool
    def clinic_info() -> str:
        """Get the address, the opening hours and the services of the clinic."""
        return (
            f"{CLINIC}, 12 Park Road. Open Monday to Saturday, 10 AM to 6 PM. "
            "Check-ups, vaccinations, grooming and surgery. A check-up costs 800 rupees."
        )

    @tool
    def find_free_slots(day: str) -> str:
        """Find the free appointment times on a weekday, for example "tuesday"."""
        day = day.strip().lower()
        if day not in DAYS:
            return f"The clinic is open Monday to Saturday. {day!r} is not one of these days."
        free = [time for time in OPENING_TIMES if (day, time) not in booked]
        return f"Free times on {day}: {', '.join(free)}." if free else f"No free times on {day}."

    @tool
    def book_appointment(owner_name: str, pet_name: str, day: str, time: str, reason: str) -> str:
        """Book an appointment at the free time that the caller chose. Call it one time for each appointment."""
        slot = (day.strip().lower(), time.strip().upper())
        if slot[0] not in DAYS or slot[1] not in OPENING_TIMES or slot in booked:
            return f"{time} on {day} is not free. Call find_free_slots again."
        booked.add(slot)
        return f"Booked {pet_name} (owner {owner_name}) on {day} at {time} for: {reason}."

    @tool
    def end_call() -> str:
        """End the call after your goodbye."""
        on_end()
        return "The call ends after your goodbye. Do not say anything more."

    to_booking = handoff("booking", "Give the call to the booking agent, when the caller wants an appointment.")
    to_reception = handoff("reception", "Give the call back to the receptionist, for questions that are not bookings.")
    reception_tools = [clinic_info, to_booking, end_call]
    booking_tools = [find_free_slots, book_appointment, to_reception, end_call]

    def agent(name: Agent, instructions: str, tools: list):
        model = chat_model().bind_tools(tools)

        async def node(state: CallState) -> dict:
            reply = await model.ainvoke([SystemMessage(instructions), *state["messages"]])
            return {"messages": [reply], "active": name}

        return node

    def active_agent(state: CallState) -> Agent:
        return state.get("active", "reception")

    def after_agent(state: CallState) -> Literal["tools", "__end__"]:
        return "tools" if state["messages"][-1].tool_calls else END

    return (
        StateGraph(CallState)
        .add_node("reception", agent("reception", RECEPTION, reception_tools))
        .add_node("booking", agent("booking", BOOKING, booking_tools))
        .add_node(
            "tools", ToolNode([clinic_info, find_free_slots, book_appointment, to_booking, to_reception, end_call])
        )
        .add_conditional_edges(START, active_agent, ["reception", "booking"])
        .add_conditional_edges("reception", after_agent, ["tools", END])
        .add_conditional_edges("booking", after_agent, ["tools", END])
        .add_conditional_edges("tools", active_agent, ["reception", "booking"])
        .compile(checkpointer=InMemorySaver())  # The memory of the call. voxchain keys it with the thread_id
    )
