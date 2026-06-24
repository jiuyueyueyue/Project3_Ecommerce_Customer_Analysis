"""
utils package
=============
通用工具层 —— 日志封装、文件操作、参数校验等公共函数。

模块：
- logger: logging 日志封装（控制台 + 文件双输出）
- file_utils: 安全文件读写、目录管理、编码检测
- validators: DataFrame 结构校验、参数类型校验装饰器
"""

from utils.logger import setup_logger, get_logger
from utils.file_utils import (
    ensure_dir,
    safe_read_csv,
    safe_write_csv,
    detect_encoding,
)
from utils.validators import (
    check_required_columns,
    validate_type,
    validate_numeric_range,
)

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
]
