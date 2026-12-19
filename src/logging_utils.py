"""Standardized logging helper for CoalPerm AI.

Provides a lightweight module logger without adding duplicate stream handlers
across Streamlit script reruns.
"""

from __future__ import annotations

import logging
import os


def get_logger(name: str = "coalperm_ai") -> logging.Logger:
    """Return a configured logger safe for repeated imports inside Streamlit."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    level_name = os.environ.get("COALPERM_LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    logger.propagate = False
    return logger
