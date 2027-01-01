"""Helpers that the examples share: the environment, the providers by name, the LLM, the microphone and the speaker.

Each example imports only from this package and from voxchain. To copy an example into your own project, copy this
folder too, or replace the helpers with your own code.
"""

from examples.shared.audio import MIC_RATE, Speaker, microphone
from examples.shared.env import require, setup
from examples.shared.llm import assistant, chat_model, get_current_time
from examples.shared.providers import PROVIDERS, providers

__all__ = [
    "MIC_RATE",
    "PROVIDERS",
    "Speaker",
    "assistant",
    "chat_model",
    "get_current_time",
    "microphone",
    "providers",
    "require",
    "setup",
]
