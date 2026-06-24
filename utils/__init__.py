"""
utils package
=============
通用工具层 —— 日志、文件、校验、文本处理、异常处理。

模块：
- logger:        logging 日志封装（控制台 + 文件双通道，RotatingFileHandler）
- file_utils:    安全文件读写、目录管理、编码检测
- validators:    DataFrame/参数类型校验
- text_utils:    文本清洗、截断、相似度计算等客服场景工具
- error_handler: 异常捕获装饰器，统一错误处理
"""

from utils.logger import setup_logger, get_logger
from utils.file_utils import ensure_dir, safe_read_csv, safe_write_csv, detect_encoding
from utils.validators import check_required_columns, validate_type, validate_numeric_range
from utils.text_utils import truncate_text, clean_message, normalize_text
from utils.error_handler import safe_execute, api_error_handler

__all__ = [
    "setup_logger",
    "get_logger",
    "ensure_dir",
    "safe_read_csv",
    "safe_write_csv",
    "detect_encoding",
    "check_required_columns",
    "validate_type",
    "validate_numeric_range",
    "truncate_text",
    "clean_message",
    "normalize_text",
    "safe_execute",
    "api_error_handler",
]
