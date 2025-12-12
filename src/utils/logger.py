"""
Centralized logging utility for the Real Estate Investment Advisor project.

Usage:
    from src.utils.logger import get_logger

    logger = get_logger(__name__)
    logger.info("Training started.")
"""

from __future__ import annotations

import logging
from logging import Logger
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Dict

# -----------------------------------------------------------------------------
# Safe import of `settings` from src.config, even when run as a script
# -----------------------------------------------------------------------------
try:
    # Normal case: project is installed as a package or run with `python -m`
    from src.config import settings
except ModuleNotFoundError:
    # Fallback: adjust sys.path so that `src` becomes importable
    import sys

    CURRENT_FILE = Path(__file__).resolve()
    PROJECT_ROOT = CURRENT_FILE.parents[2]  # .../real_estate_investment_advisor
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from src.config import settings  # type: ignore[no-redef]


# Cache of already-configured loggers to avoid duplicate handlers
_LOGGER_CACHE: Dict[str, Logger] = {}


def _ensure_log_dir(path: Path) -> None:
    """Ensure that the directory for log files exists."""
    path.mkdir(parents=True, exist_ok=True)


def _get_log_level(level_name: str) -> int:
    """
    Convert a string log level to the corresponding logging level.
    Falls back to INFO if the provided name is invalid.
    """
    level = getattr(logging, level_name.upper(), logging.INFO)
    if not isinstance(level, int):
        level = logging.INFO
    return level


def get_logger(name: str = "real_estate_investment_advisor") -> Logger:
    """
    Get a configured logger instance.

    - Uses the log level from settings.logging.level
    - Logs to both console (stdout) and a rotating log file
    - Ensures handlers are not added multiple times for the same logger

    Args:
        name: The logger name, typically __name__ of the caller.

    Returns:
        A configured `logging.Logger` instance.
    """
    if name in _LOGGER_CACHE:
        return _LOGGER_CACHE[name]

    log_cfg = settings.logging

    # Ensure log directory exists
    _ensure_log_dir(log_cfg.log_dir)

    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(_get_log_level(log_cfg.level))
    logger.propagate = False  # Avoid double logging if root logger also has handlers

    # -------------------------------------------------------------------------
    # Formatter
    # -------------------------------------------------------------------------
    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # -------------------------------------------------------------------------
    # Console handler
    # -------------------------------------------------------------------------
    console_handler = logging.StreamHandler()
    console_handler.setLevel(_get_log_level(log_cfg.level))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # -------------------------------------------------------------------------
    # File handler (Rotating)
    # -------------------------------------------------------------------------
    file_handler = RotatingFileHandler(
        filename=log_cfg.log_file,
        maxBytes=5 * 1024 * 1024,  # 5 MB
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(_get_log_level(log_cfg.level))
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Cache and return
    _LOGGER_CACHE[name] = logger
    return logger


# Optional: basic test when running this module directly
if __name__ == "__main__":
    logger = get_logger(__name__)
    logger.info("Logger initialized successfully for debugging.")
    logger.debug("This is a debug message (may be hidden if LOG_LEVEL > DEBUG).")
