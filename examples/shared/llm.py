"""The chat model of the examples, a small tool, and a general assistant agent."""

from datetime import datetime

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver

from examples.shared.env import require

INSTRUCTIONS = (
    "You are in a real-time voice conversation. Your replies are spoken aloud, so answer in one to three short, "
    "plain sentences. Never use markdown, lists or emojis. Call get_current_time for questions about the time."
)


def chat_model(model: str = "openai/gpt-oss-120b") -> ChatGroq:
    """Return a fast chat model on Groq. Replace it with any LangChain chat model."""
    require("GROQ_API_KEY")
    # A spoken reply is short. The limit stops a reply that repeats itself, which this model sometimes does.
    return ChatGroq(model=model, max_tokens=400)


@tool
def get_current_time() -> str:
    """Get the current local date and time."""
    return datetime.now().strftime("%A, %d %B %Y, %I:%M %p")


def assistant():
    """Return a general voice assistant: a LangGraph agent with one tool and a memory of the conversation."""
    return create_agent(
        chat_model(), tools=[get_current_time], system_prompt=INSTRUCTIONS, checkpointer=InMemorySaver()
    )
