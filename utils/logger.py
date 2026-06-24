"""
logger.py
=========
标准化 logging 日志系统。

功能：
    1. 控制台 + RotatingFileHandler 双通道
    2. 控制台 INFO，文件 DEBUG，按需分级
    3. 全局 logger 缓存，避免重复初始化
"""
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from config.settings import (
    LOG_FORMAT,
    LOG_DATE_FORMAT,
    LOG_LEVEL_CONSOLE,
    LOG_LEVEL_FILE,
    LOG_FILENAME,
    LOG_MAX_BYTES,
    LOG_BACKUP_COUNT,
    OUTPUT_LOGS_DIR,
)

_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

_logger_cache: dict = {}
_initialized: bool = False


def setup_logger(
    name: Optional[str] = None,
    log_file: Optional[Path] = None,
    console_level: Optional[str] = None,
    file_level: Optional[str] = None,
) -> logging.Logger:
    """初始化日志系统（全局仅执行一次）。

    Args:
        name:           logger 名称，默认 root
        log_file:       日志文件路径，默认 output/logs/app.log
        console_level:  控制台级别，默认 INFO
        file_level:     文件级别，默认 DEBUG

    Returns:
        logging.Logger: 配置完成的 logger 实例
    """
    global _initialized

    logger_name = name or __name__
    if logger_name in _logger_cache:
        return _logger_cache[logger_name]

    logger = logging.getLogger(logger_name)

    if not _initialized:
        logger.setLevel(logging.DEBUG)

        console_lvl = _LEVEL_MAP.get(
            (console_level or LOG_LEVEL_CONSOLE).upper(), logging.INFO
        )
        file_lvl = _LEVEL_MAP.get(
            (file_level or LOG_LEVEL_FILE).upper(), logging.DEBUG
        )

        formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

        # 控制台 handler
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(console_lvl)
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # 文件 handler（自动轮转）
        try:
            OUTPUT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(
                log_file or (OUTPUT_LOGS_DIR / LOG_FILENAME),
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            fh.setLevel(file_lvl)
            fh.setFormatter(formatter)
            logger.addHandler(fh)
            logger.debug("日志文件: %s", log_file or (OUTPUT_LOGS_DIR / LOG_FILENAME))
        except (PermissionError, OSError) as e:
            logger.warning("无法创建文件日志 handler: %s", e)

        _initialized = True
        logger.info("日志系统初始化完成")

    _logger_cache[logger_name] = logger
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """获取已配置的 logger 实例。

    Args:
        name: logger 名称，默认调用方 __name__

    Returns:
        logging.Logger
    """
    logger_name = name or __name__
    if logger_name not in _logger_cache:
        return setup_logger(logger_name)
    return _logger_cache[logger_name]
