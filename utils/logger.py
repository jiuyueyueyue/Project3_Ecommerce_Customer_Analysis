"""
logger.py
=========
标准化日志系统封装。

功能：
    1. 控制台 + 文件双通道日志输出
    2. 支持分级记录（DEBUG/INFO/WARNING/ERROR/CRITICAL）
    3. 自动按日期轮转，避免日志文件过大
    4. 全局统一 logger 实例获取接口

设计原则：
    - 替换项目中所有零散 print() 调用
    - 控制台输出 INFO 级别，文件记录 DEBUG 级别
    - 日志格式包含时间戳、模块名、函数名、行号，方便排查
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

# ============================================================================
# 日志级别映射
# ============================================================================
_LOG_LEVEL_MAP = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}

# 全局 logger 缓存，避免重复创建
_logger_cache: dict = {}
_initialized: bool = False


def setup_logger(
    name: Optional[str] = None,
    log_file: Optional[Path] = None,
    console_level: Optional[str] = None,
    file_level: Optional[str] = None,
) -> logging.Logger:
    """初始化日志系统（全局仅执行一次），返回配置好的 logger。

    特性：
        - 控制台 handler: INFO 级别，简洁输出
        - 文件 handler: DEBUG 级别，详细记录（自动轮转，单文件≤10MB，保留5个历史）
        - 重复调用时返回已缓存的 root logger

    Args:
        name: logger 名称，默认使用 root logger
        log_file: 日志文件路径，默认使用 config 中的 OUTPUT_LOGS_DIR / LOG_FILENAME
        console_level: 控制台日志级别，默认 INFO
        file_level: 文件日志级别，默认 DEBUG

    Returns:
        logging.Logger: 配置完成的 logger 实例

    Example:
        >>> logger = setup_logger(__name__)
        >>> logger.info("数据加载完成")
        >>> logger.error("文件不存在: %s", file_path)
    """
    global _initialized

    logger_name = name or __name__
    if logger_name in _logger_cache:
        return _logger_cache[logger_name]

    # 创建 logger
    logger = logging.getLogger(logger_name)

    if not _initialized:
        logger.setLevel(logging.DEBUG)  # logger 自身设为最低级别，由 handler 控制实际输出

        # 解析日志级别
        console_lvl = _LOG_LEVEL_MAP.get(
            (console_level or LOG_LEVEL_CONSOLE).upper(), logging.INFO
        )
        file_lvl = _LOG_LEVEL_MAP.get(
            (file_level or LOG_LEVEL_FILE).upper(), logging.DEBUG
        )

        # 日志格式器
        formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

        # ---- 控制台 Handler ----
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(console_lvl)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

        # ---- 文件 Handler (RotatingFileHandler) ----
        try:
            OUTPUT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
            file_path = log_file or (OUTPUT_LOGS_DIR / LOG_FILENAME)

            file_handler = RotatingFileHandler(
                file_path,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setLevel(file_lvl)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

            logger.debug("日志文件路径: %s", file_path)
        except (PermissionError, OSError) as e:
            # 文件日志创建失败时至少保证控制台日志可用
            logger.warning("无法创建文件日志 handler: %s", e)

        _initialized = True
        logger.info("日志系统初始化完成")

    _logger_cache[logger_name] = logger
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """获取已配置的 logger 实例（便捷函数）。

    如果全局日志系统未初始化，会自动调用 setup_logger()。

    Args:
        name: logger 名称，默认使用调用模块的 __name__

    Returns:
        logging.Logger: logger 实例

    Example:
        >>> from utils.logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("清洗数据：%d 行", len(df))
    """
    logger_name = name or __name__
    if logger_name not in _logger_cache:
        return setup_logger(logger_name)
    return _logger_cache[logger_name]
