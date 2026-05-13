"""
Configuration — loads and validates environment variables.
Copy .env.example to .env and fill in your keys before running.
"""

from __future__ import annotations
import os
import sys
import logging
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
load_dotenv(Path(__file__).parent / ".env")


def validate_config() -> dict:
    """Validate required environment variables and return config dict."""
    errors = []

    anthropic_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not anthropic_key or not anthropic_key.startswith("sk-ant-"):
        errors.append("❌ ANTHROPIC_API_KEY is missing or invalid (must start with 'sk-ant-')")

    if errors:
        print("\n".join(errors))
        print("\n💡 Copy .env.example to .env and fill in your API keys.\n")
        sys.exit(1)

    config = {
        "anthropic_api_key": anthropic_key,
        "anthropic_model":   os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-20250514"),
        "tavily_api_key":    os.environ.get("TAVILY_API_KEY", ""),   # Optional
        "log_level":         os.environ.get("LOG_LEVEL", "INFO"),
        "output_dir":        os.environ.get("OUTPUT_DIR", "reports"),
    }
    return config


def setup_logging(level: str = "INFO") -> None:
    """Configure logging for the entire application."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )
    # Quiet noisy libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
    logging.getLogger("langchain").setLevel(logging.WARNING)
