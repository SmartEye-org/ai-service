"""Structured logging setup for AI service."""
import logging


def configure_logging(debug: bool = False) -> None:
    """Configure root logging format and level."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
