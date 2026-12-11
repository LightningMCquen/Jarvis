"""
MARK-3 Logging Utilities
========================
Consistent, readable logging across all modules.
"""

from __future__ import annotations

import logging
import sys

_CONFIGURED = False

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging and update its level."""
    global _CONFIGURED
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    if not _CONFIGURED:
        logging.basicConfig(
            level=numeric_level,
            format=_FORMAT,
            datefmt=_DATEFMT,
            stream=sys.stdout,
        )
        _CONFIGURED = True
    else:
        logging.getLogger().setLevel(numeric_level)
    for logger_name in ("httpx", "httpx2", "httpcore", "openai", "google_genai"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger (auto-configures logging on first use)."""
    setup_logging()
    return logging.getLogger(name)
