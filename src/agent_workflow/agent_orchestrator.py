"""
agent_orchestrator.py
=====================
Agent 总调度器 —— 统一管理三大业务 Agent，协调多步骤任务流程。

设计模式：
    1. 工厂模式：根据场景类型创建对应 Agent
    2. 策略模式：不同业务使用不同的 Prompt 和工具链
    3. 管道模式：Agent 之间可串联执行（如 数据分析 → 异常检测 → 报表生成）

扩展思路（面试/简历可描述）：
    - Prompt 调优：A/B 测试不同 Prompt 模板，优化回答准确率
    - 工作流优化：引入 DAG 有向无环图编排，支持并行 Agent
    - 场景拓展：对接 ERP/CRM 系统，实现端到端自动化
    - 评估体系：建立 Agent 输出质量评估指标（准确率/响应时间/用户满意度）
"""
from typing import Any, Callable, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)

# Agent 注册表
_agent_registry: Dict[str, Callable] = {}


def register_agent(name: str) -> Callable:
    """装饰器：将函数注册为 Agent。

    使用方式：
        @register_agent("customer_service")
        def run_customer_service_agent(query: str, **kwargs):
            ...

    Args:
        name: Agent 名称
    """

    def decorator(func: Callable) -> Callable:
        _agent_registry[name] = func
        logger.debug("Agent 已注册: %s → %s", name, func.__name__)
        return func

    return decorator


def list_agents() -> List[str]:
    """列出所有已注册的 Agent 名称。

    Returns:
        List[str]: Agent 名称列表
    """
    return sorted(_agent_registry.keys())


def run_agent(
    agent_name: str,
    **kwargs,
) -> Optional[str]:
    """按名称运行指定的 Agent。

    Args:
        agent_name: Agent 名称（需已注册）
        **kwargs: 传递给 Agent 的参数

    Returns:
        Optional[str]: Agent 运行结果文本，失败返回 None

    Example:
        >>> result = run_agent("customer_service", query="如何退换货？")
        >>> print(result)
    """
    if agent_name not in _agent_registry:
        available = list_agents()
        logger.error(
            "Agent '%s' 不存在。可用 Agent: %s", agent_name, available
        )
        return None

    agent_func = _agent_registry[agent_name]

    try:
        logger.info("启动 Agent: %s", agent_name)
        result = agent_func(**kwargs)
        logger.info("Agent '%s' 执行完成", agent_name)
        return result
    except Exception as e:
        logger.error("Agent '%s' 执行失败: %s", agent_name, e, exc_info=True)
        return None


def run_agent_pipeline(
    pipeline: List[Dict[str, Any]],
) -> Dict[str, Optional[str]]:
    """按顺序执行 Agent 管道（前一个 Agent 的输出作为下一个的输入）。

    典型场景：
        数据分析 Agent → 异常检测 Agent → 复盘报表生成

    Args:
        pipeline: Agent 管道定义列表，每项格式：
            {"agent": "agent_name", "params": {...}}

    Returns:
        Dict[str, Optional[str]]: 各 Agent 执行结果

    Example:
        >>> results = run_agent_pipeline([
        ...     {"agent": "data_analyst", "params": {"data_summary": "..."}},
        ...     {"agent": "anomaly_detector", "params": {"monitoring_data": "..."}},
        ... ])
    """
    results: Dict[str, Optional[str]] = {}
    previous_result: Optional[str] = None

    logger.info("Agent 管道启动: %d 个步骤", len(pipeline))

    for i, step in enumerate(pipeline):
        agent_name = step.get("agent", "")
        params = step.get("params", {}).copy()

        # 将前一步结果注入
        if previous_result:
            params["previous_result"] = previous_result

        result = run_agent(agent_name, **params)
        results[agent_name] = result
        previous_result = result

        logger.info(
            "管道步骤 %d/%d 完成: %s", i + 1, len(pipeline), agent_name
        )

        # 如果某一步失败，终止管道
        if result is None:
            logger.warning("Agent '%s' 执行失败，管道终止", agent_name)
            break

    return results


def auto_register_all_agents() -> None:
    """自动注册所有内置 Agent（延迟导入避免循环依赖）。

    在应用启动时调用一次即可。
    """
    # 检查是否已注册
    registered = set(_agent_registry.keys())
    expected = {"customer_service", "data_analyst", "anomaly_detector"}

    if expected.issubset(registered):
        return  # 均已注册

    # 延迟导入
    from src.agent_workflow.customer_service import run_customer_service_agent
    from src.agent_workflow.data_analyst import run_data_analyst_agent
    from src.agent_workflow.anomaly_detector import run_anomaly_detector_agent

    # 注册（如果尚未注册）
    if "customer_service" not in registered:
        _agent_registry["customer_service"] = run_customer_service_agent
        logger.debug("自动注册: customer_service")

    if "data_analyst" not in registered:
        _agent_registry["data_analyst"] = run_data_analyst_agent
        logger.debug("自动注册: data_analyst")

    if "anomaly_detector" not in registered:
        _agent_registry["anomaly_detector"] = run_anomaly_detector_agent
        logger.debug("自动注册: anomaly_detector")

    logger.info("已注册 %d 个 Agent: %s", len(_agent_registry), list(_agent_registry.keys()))
