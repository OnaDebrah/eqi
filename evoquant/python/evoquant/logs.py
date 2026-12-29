"""Optional logging. EvoQuant writes no log until you ask for one.

    from evoquant.logs import enable_logging
    enable_logging()                              # messages on the screen
    enable_logging("DEBUG", file="evoquant.log")  # more detail, added to a file

Every logger sits under the name ``evoquant``, so a program that already uses Python's
``logging`` can configure it there instead. API keys are never logged.
"""
import logging

__all__ = ["enable_logging", "disable_logging"]

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
_handler = None


def enable_logging(level="INFO", file=None):
    """Send EvoQuant's messages to the screen, or to ``file``. A second call replaces the first."""
    global _handler
    logger = logging.getLogger("evoquant")
    before = logger.level
    logger.setLevel(level.upper() if isinstance(level, str) else level)   # a bad level stops here
    try:
        handler = logging.StreamHandler() if file is None else logging.FileHandler(file, encoding="utf-8")
    except OSError:
        logger.setLevel(before)
        raise
    disable_logging()
    logger.setLevel(level.upper() if isinstance(level, str) else level)
    handler.setFormatter(logging.Formatter(_FORMAT))
    logger.addHandler(handler)
    _handler = handler
    return logger


def disable_logging():
    """Undo ``enable_logging``."""
    global _handler
    logger = logging.getLogger("evoquant")
    if _handler is not None:
        logger.removeHandler(_handler)
        _handler.close()
        _handler = None
    logger.setLevel(logging.NOTSET)
