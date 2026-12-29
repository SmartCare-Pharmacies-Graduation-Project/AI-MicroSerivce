"""
Logging for SmartCare-AI.

Logging is configured exactly once, on the *root* logger, so every module (and
third-party libraries) share one set of handlers. The previous implementation
attached a fresh console + rotating-file handler to every module's logger,
which produced several writers on the same log file.

Environment:
    LOG_LEVEL      DEBUG | INFO | WARNING | ERROR      (default INFO)
    LOG_FORMAT     text | json                         (default text)
    LOG_TO_FILE    true | false                        (default true)
    LOG_FILE       path of the rotating log file       (default logs/app.log)

Every record carries ``request_id`` (REST + gRPC) when one is in scope, so a
single request can be followed across log lines.
"""
from __future__ import annotations

import contextvars
import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_configured = False

_TEXT_FORMAT = (
    "%(asctime)s - %(name)s - %(levelname)s - [%(request_id)s] - %(funcName)s - %(message)s"
)
# LogRecord attributes that are NOT user-supplied `extra=` fields.
_RESERVED = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {
    "message", "asctime", "request_id", "taskName",
}


class RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """One JSON object per line — what log aggregators (ELK, Loki, Azure) want."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "func": record.funcName,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(
    level: Optional[str] = None,
    fmt: Optional[str] = None,
    to_file: Optional[bool] = None,
    log_file: Optional[str] = None,
    force: bool = False,
) -> None:
    """Idempotent root-logger setup. Pass force=True to reconfigure."""
    global _configured
    if _configured and not force:
        return

    level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    fmt = (fmt or os.getenv("LOG_FORMAT", "text")).lower()
    if to_file is None:
        to_file = os.getenv("LOG_TO_FILE", "true").lower() in {"1", "true", "yes", "on"}
    log_file = log_file or os.getenv("LOG_FILE", "logs/app.log")

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(getattr(logging, level, logging.INFO))

    formatter: logging.Formatter = (
        JsonFormatter() if fmt == "json" else logging.Formatter(_TEXT_FORMAT, "%Y-%m-%d %H:%M:%S")
    )
    request_filter = RequestIdFilter()

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    console.addFilter(request_filter)
    root.addHandler(console)

    if to_file:
        try:
            path = Path(log_file)
            path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
            )
            file_handler.setFormatter(formatter)
            file_handler.addFilter(request_filter)
            root.addHandler(file_handler)
        except OSError as exc:  # read-only filesystem etc. — never fail boot over logs
            root.warning("File logging disabled (%s): %s", log_file, exc)

    # Chatty libraries.
    for noisy in ("urllib3", "httpx", "httpcore", "PIL", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def setup_logger(name: str = "smartcare", log_level: Optional[str] = None) -> logging.Logger:
    """Backwards-compatible entry point used by create_app()."""
    configure_logging(level=log_level)
    return logging.getLogger(name)


def get_logger(name: str = "smartcare") -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
