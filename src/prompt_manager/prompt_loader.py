"""
prompt_loader.py
================
提示词模板加载器 —— 支持变量注入、模板继承、格式化输出。

设计原则：
    1. 与 LangChain PromptTemplate 完全兼容
    2. 支持部分变量填充（partial fill）
    3. 模板缺失时有清晰报错
"""
from typing import Any, Dict, List, Optional

from src.prompt_manager.templates import PROMPT_TEMPLATES, PROMPT_DESCRIPTIONS
from utils.logger import get_logger

logger = get_logger(__name__)


def get_template(template_name: str) -> str:
    """获取指定名称的提示词模板原始字符串。

    Args:
        template_name: 模板名称（见 PROMPT_TEMPLATES 键列表）

    Returns:
        str: 原始模板字符串

    Raises:
        KeyError: 模板名称不存在

    Example:
        >>> tmpl = get_template("customer_service")
        >>> print(tmpl[:50])
    """
    if template_name not in PROMPT_TEMPLATES:
        available = list(PROMPT_TEMPLATES.keys())
        raise KeyError(
            f"模板 '{template_name}' 不存在。可用模板: {available}"
        )
    return PROMPT_TEMPLATES[template_name]


def fill_template(
    template_name: str,
    variables: Dict[str, str],
    partial: bool = False,
) -> str:
    """向模板中填入变量，生成最终 Prompt。

    Args:
        template_name: 模板名称
        variables: 变量名到值的映射
        partial: 是否允许部分填充（True=缺失变量保留占位符，False=缺失时报错）

    Returns:
        str: 填充后的完整 Prompt 字符串

    Raises:
        KeyError: 模板不存在或变量缺失（partial=False 时）

    Example:
        >>> prompt = fill_template(
        ...     "data_analyst",
        ...     {"data_summary": "10000条订单", "task_description": "分析月销售额趋势"}
        ... )
    """
    template = get_template(template_name)

    if partial:
        # 部分填充模式：使用 str.format_map 的安全替代
        result = template
        for key, value in variables.items():
            result = result.replace("{" + key + "}", str(value))
    else:
        try:
            result = template.format(**variables)
        except KeyError as e:
            missing_key = str(e).strip("'")
            # 分析模板中的占位符，定位缺失变量
            import re
            placeholders = re.findall(r"\{(\w+)\}", template)
            raise KeyError(
                f"模板 '{template_name}' 填充失败：缺少变量 '{missing_key}'。"
                f"模板需要的变量: {placeholders}，"
                f"已提供: {list(variables.keys())}"
            ) from e

    logger.debug("模板填充成功: %s (%d 个变量)", template_name, len(variables))
    return result


def list_templates() -> List[Dict[str, str]]:
    """列出所有可用模板及其描述。

    Returns:
        List[Dict]: 模板列表，每项包含 name 和 description
    """
    return [
        {
            "name": name,
            "description": PROMPT_DESCRIPTIONS.get(name, ""),
        }
        for name in PROMPT_TEMPLATES
    ]


def get_template_variables(template_name: str) -> List[str]:
    """提取模板中的所有占位变量名。

    Args:
        template_name: 模板名称

    Returns:
        List[str]: 变量名列表（按出现顺序去重）
    """
    import re
    template = get_template(template_name)
    # 匹配 {variable_name} 格式的占位符
    variables = re.findall(r"\{(\w+)\}", template)
    # 去重保持顺序
    seen: set = set()
    result: list = []
    for v in variables:
        if v not in seen:
            seen.add(v)
            result.append(v)
    return result


def create_langchain_prompt(
    template_name: str,
    input_variables: Optional[List[str]] = None,
):
    """基于模板创建 LangChain PromptTemplate 对象。

    这是一个可选函数，需要安装 langchain 才能使用。
    如果 langchain 不可用，会记录警告并返回 None。

    Args:
        template_name: 模板名称
        input_variables: 输入变量列表（None=自动从模板提取）

    Returns:
        langchain.prompts.PromptTemplate | None
    """
    try:
        from langchain.prompts import PromptTemplate
    except ImportError:
        logger.warning(
            "langchain 未安装，无法创建 PromptTemplate。"
            "请执行: pip install langchain"
        )
        return None

    template = get_template(template_name)
    if input_variables is None:
        input_variables = get_template_variables(template_name)

    return PromptTemplate(
        template=template,
        input_variables=input_variables,
    )
