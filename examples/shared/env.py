"""The API keys and the logs of the examples."""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[2]


def setup(level: int = logging.INFO) -> None:
    """Load the API keys from the .env file at the repo root, and show the voxchain logs."""
    load_dotenv(REPO / ".env")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    logging.getLogger("voxchain").setLevel(level)


def require(*names: str) -> None:
    """Stop with a clear message if an environment variable is missing."""
    if missing := [name for name in names if not os.getenv(name)]:
        raise SystemExit(f"Set {', '.join(missing)} in the .env file at the repo root")
