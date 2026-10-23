"""Logging setup shared by all modules: console output plus a rotating file in logs/."""

from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

from cinematch.utils.config import resolve_path

_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes to stdout and logs/cinematch.log.

    Calling this twice with the same name won't add duplicate handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(os.environ.get("CINEMATCH_LOG_LEVEL", "INFO"))
    formatter = logging.Formatter(_FORMAT)

    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_dir = resolve_path(os.environ.get("CINEMATCH_LOG_DIR", "logs"))
    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        log_dir / "cinematch.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.propagate = False
    return logger
