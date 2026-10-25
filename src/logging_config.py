"""Application-wide logging configuration."""

import logging
import sys

RESET = "\033[0m"
BLUE = "\033[34m"
CYAN = "\033[36m"
GREEN = "\033[32m"
MAGENTA = "\033[35m"
RED = "\033[31m"
YELLOW = "\033[33m"

LEVEL_COLORS = {
    logging.DEBUG: CYAN,
    logging.INFO: RESET,
    logging.WARNING: YELLOW,
    logging.ERROR: RED,
    logging.CRITICAL: MAGENTA,
}

LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}
SOURCE_WIDTH = 24


class ColoredFormatter(logging.Formatter):
    """Format log records with level-based or per-call colors."""

    def __init__(self, use_colors: bool = True) -> None:
        """Initialize the formatter.

        Args:
            use_colors: Whether ANSI color codes should be included.
        """
        super().__init__(
            fmt=f"%(asctime)s %(levelname)s %(source)-{SOURCE_WIDTH}s"
            " => %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        """Format one log record and apply its level color."""
        setattr(record, "source", f"{record.filename}:{record.lineno}")
        message = super().format(record)
        if not self.use_colors:
            return message

        color_override = getattr(record, "log_color", None)
        if color_override is not None:
            if not isinstance(color_override, str):
                raise TypeError("log_color must be an ANSI color string")
            color = color_override
        else:
            color = LEVEL_COLORS.get(record.levelno, "")
        return f"{color}{message}{RESET}" if color else message


def _configure_logging(level: str) -> None:
    """Configure application logging at the requested level.

    Args:
        level: Logging level name, such as ``DEBUG`` or ``INFO``.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(ColoredFormatter(use_colors=sys.stderr.isatty()))

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(LOG_LEVELS[level.upper()])
