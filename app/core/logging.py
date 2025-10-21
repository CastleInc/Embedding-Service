"""
Logging configuration for the Embedding Service.
"""
import logging
import sys

from app.config import config


def setup_logging() -> logging.Logger:
    """Configure application-wide logging and return a root logger."""
    log_level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)

    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    logger = logging.getLogger("embedding_service")
    logger.setLevel(log_level)
    return logger


# Global logger instance for convenience imports
logger = setup_logging()

