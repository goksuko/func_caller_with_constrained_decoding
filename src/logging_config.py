"""Application-wide logging configuration."""

import logging
import sys

RESET = "\033[0m"
LEVEL_COLORS = {
    logging.DEBUG: "\033[36m",
    logging.INFO: "\033[0m",
    logging.WARNING: "\033[33m",
    logging.ERROR: "\033[31m",
    logging.CRITICAL: "\033[35m",
}

LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class ColoredFormatter(logging.Formatter):
    """Format log records with colors based on their severity level."""

    def __init__(self, use_colors: bool = True) -> None:
        """Initialize the formatter.

        Args:
            use_colors: Whether ANSI color codes should be included.
        """
        super().__init__(
            fmt="%(asctime)s %(levelname)s %(filename)s:%(lineno)d"
            " => %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        self.use_colors = use_colors

    def format(self, record: logging.LogRecord) -> str:
        """Format one log record and apply its level color."""
        message = super().format(record)
        if not self.use_colors:
            return message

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
