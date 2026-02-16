"""统一使用 loguru 作为日志库，便于 CLI --verbose 控制级别。"""

from __future__ import annotations

import sys

from loguru import logger


def set_verbose(verbose: bool) -> None:
    """verbose=True 时输出 DEBUG，否则只输出 INFO 及以上。"""
    level = "DEBUG" if verbose else "INFO"
    logger.remove()
    logger.add(sys.stderr, level=level, format="<level>{level: <8}</level> | {message}")
