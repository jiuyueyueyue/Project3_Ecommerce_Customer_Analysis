"""
template_loader.py
==================
Prompt 模板加载器 —— 从 templates/ 目录加载场景化提示词。

支持功能：
    1. 按名称加载模板
    2. 变量注入（{variable} 占位符替换）
    3. 模板列表查询
"""
import re
from typing import Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

# 模板注册表（由各 templates/*.py 注册填充）
_TEMPLATE_REGISTRY: Dict[str, str] = {}


def register_template(name: str, template: str) -> None:
    """注册 Prompt 模板。

    Args:
        name:     模板名称
        template: 模板字符串（支持 {variable} 占位符）
    """
    _TEMPLATE_REGISTRY[name] = template
    logger.debug("模板已注册: %s", name)


def get_template(name: str) -> str:
    """获取模板原始字符串。

    Args:
        name: 模板名称

    Returns:
        str: 模板字符串

    Raises:
        KeyError: 模板不存在
    """
    if name not in _TEMPLATE_REGISTRY:
        available = list(_TEMPLATE_REGISTRY.keys())
        raise KeyError(f"模板 '{name}' 不存在。可用: {available}")
    return _TEMPLATE_REGISTRY[name]


def fill_template(name: str, variables: Dict[str, str]) -> str:
    """填充模板变量。

    Args:
        name:      模板名称
        variables: 变量名 → 值 映射

    Returns:
        str: 填充后的 Prompt

    Raises:
        KeyError: 模板不存在或变量缺失
    """
    template = get_template(name)
    try:
        return template.format(**variables)
    except KeyError as e:
        placeholders = re.findall(r"\{(\w+)\}", template)
        missing = str(e).strip("'")
        raise KeyError(
            f"模板 '{name}' 缺少变量 '{missing}'。"
            f"模板变量: {placeholders}, 已提供: {list(variables.keys())}"
        ) from e


def list_templates() -> List[str]:
    """列出所有已注册模板名称。

    Returns:
        List[str]: 模板名称列表
    """
    return sorted(_TEMPLATE_REGISTRY.keys())


def auto_load_all_templates() -> int:
    """自动加载 templates/ 目录下所有模板。

    在各个 templates/*.py 模块被导入时，
    它们会调用 register_template() 将自己注册到 _TEMPLATE_REGISTRY。

    Returns:
        int: 已加载的模板数量
    """
    # 延迟导入，避免循环依赖
    from src.prompt_center.templates import faq             # noqa: F401
    from src.prompt_center.templates import after_sales     # noqa: F401
    from src.prompt_center.templates import order_inquiry   # noqa: F401
    from src.prompt_center.templates import human_transfer  # noqa: F401

    count = len(_TEMPLATE_REGISTRY)
    logger.info("已加载 %d 个 Prompt 模板", count)
    return count
