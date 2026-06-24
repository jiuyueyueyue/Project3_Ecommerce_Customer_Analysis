"""
main.py
=======
Project3_Ecommerce_Customer_Analysis —— 跨境电商运营AI自动化分析系统 唯一启动入口。

运行模式：
    python main.py pipeline     # 数据分析流水线（数据清洗→RFM→聚类→可视化）
    python main.py agent        # AI Agent 模式（智能客服/数据分析/异常检测）
    python main.py full         # 全业务流程（pipeline + agent + 报表生成）
    python main.py init-kb      # 初始化 RAG 知识库

使用方式：
    python main.py pipeline
    python main.py pipeline --data data/raw/raw_data.csv
    python main.py agent --agent customer_service --query "如何退换货？"
    python main.py full
    python main.py --help

项目架构：
    config/          → 全局配置、路径常量、大模型参数
    data/            → 原始数据、清洗后数据、知识库文档
    src/
      ├── data_pipeline/   → 数据采集、清洗、RFM、聚类建模、可视化
      ├── rag_engine/      → RAG知识库、Chroma向量库、语义检索
      ├── agent_workflow/  → LangChain Agent编排(智能客服/数据分析/异常检测)
      ├── prompt_manager/  → 统一提示词模板管理
      └── erp_interface/   → ERP系统扩展接口（预留）
    utils/           → 日志封装、文件工具、参数校验
    vector_store/    → Chroma 向量数据持久化
    output/          → 自动生成报表、日志、模型文件
"""
import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# ============================================================================
# 项目根路径设置
# ============================================================================
_BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_BASE_DIR))

# ============================================================================
# 初始化日志系统（最先执行）
# ============================================================================
from utils.logger import setup_logger

logger = setup_logger("main")

# ============================================================================
# 配置导入
# ============================================================================
from config.settings import (
    BASE_DIR,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    DATA_KNOWLEDGE_DIR,
    IMG_DIR,
    OUTPUT_REPORTS_DIR,
    OUTPUT_MODELS_DIR,
    VECTOR_STORE_DIR,
    FILENAME_RAW_DATA,
    FILENAME_CLUSTERED_CUSTOMERS,
    FILENAME_BUSINESS_KNOWLEDGE,
    K_RANGE_MIN,
    K_RANGE_MAX,
    ensure_directories,
)
from config.llm_config import validate_llm_config


# ============================================================================
# CLI 界面
# ============================================================================
def print_banner() -> None:
    """打印项目启动横幅。"""
    banner = r"""
╔══════════════════════════════════════════════════════════════════╗
║                                                                  ║
║   Project3: 跨境电商运营AI自动化分析系统                         ║
║   Cross-Border Ecommerce AI Automation Analysis Platform         ║
║                                                                  ║
║   技术栈: Python + LangChain + Chroma + Scikit-learn             ║
║   能力: RFM分群 + RAG智能问答 + 异常检测 + 自动报表              ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(banner)
    logger.info("系统启动 | %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


# ============================================================================
# 模式 1: 数据分析流水线
# ============================================================================
def run_pipeline_mode(
    data_path: Optional[str] = None,
    use_sample: bool = False,
    k_min: int = K_RANGE_MIN,
    k_max: int = K_RANGE_MAX,
    save_model_flag: bool = True,
) -> dict:
    """执行完整的数据分析流水线（数据清洗→RFM特征→EDA→聚类）。

    Args:
        data_path: 外部数据文件路径
        use_sample: 是否使用示例数据
        k_min: K值搜索下限
        k_max: K值搜索上限
        save_model_flag: 是否保存模型

    Returns:
        dict: 流水线执行结果
    """
    logger.info("=" * 60)
    logger.info("模式: 数据分析流水线 (Pipeline)")
    logger.info("=" * 60)

    # ---- 导入 ----
    from src.data_pipeline import (
        load_data,
        check_data_quality,
        clean_data,
        create_rfm_features,
        save_data,
        generate_sample_data,
        generate_eda_report,
        run_full_clustering_pipeline,
        plot_cluster_distribution,
    )

    # ---- 1. 数据加载 ----
    logger.info("步骤 1/6: 数据加载")
    if data_path:
        df_raw = load_data(data_path)
    elif use_sample:
        df_raw = generate_sample_data()
    else:
        # 检查默认数据文件是否存在
        default_path = DATA_RAW_DIR / FILENAME_RAW_DATA
        if default_path.exists():
            df_raw = load_data(str(default_path))
        else:
            logger.info("未找到数据文件，使用示例数据")
            df_raw = generate_sample_data()

    raw_path = DATA_RAW_DIR / FILENAME_RAW_DATA
    save_data(df_raw, str(raw_path))

    # ---- 2. 数据质量检查 ----
    logger.info("步骤 2/6: 数据质量检查")
    quality_report = check_data_quality(df_raw)

    # ---- 3. 数据清洗 ----
    logger.info("步骤 3/6: 数据清洗")
    df_clean = clean_data(df_raw)
    clean_path = DATA_PROCESSED_DIR / "cleaned_data.csv"
    save_data(df_clean, str(clean_path))

    # ---- 4. RFM 特征构造 ----
    logger.info("步骤 4/6: RFM 特征构造")
    rfm = create_rfm_features(df_clean)
    rfm_path = DATA_PROCESSED_DIR / "rfm_features.csv"
    save_data(rfm, str(rfm_path))

    # ---- 5. EDA 探索性分析 ----
    logger.info("步骤 5/6: EDA 可视化")
    eda_report = generate_eda_report(rfm, df_clean, IMG_DIR)
    for name, path in eda_report.items():
        logger.info("  [OK] %s -> %s", name, path)

    # ---- 6. K-Means 聚类 ----
    logger.info("步骤 6/6: K-Means 聚类分群")
    cluster_results = run_full_clustering_pipeline(
        rfm,
        k_range=(k_min, k_max),
        output_dir=str(IMG_DIR),
        model_dir=str(OUTPUT_MODELS_DIR),
        save_model_flag=save_model_flag,
    )

    rfm_clustered = cluster_results["rfm_clustered"]
    best_k = cluster_results["k_evaluation"]["best_k"]

    # 聚类分布图
    cluster_plot = plot_cluster_distribution(rfm_clustered, output_dir=str(IMG_DIR))
    logger.info("  [OK] 聚类分布图 -> %s", cluster_plot)

    # 保存聚类结果
    clustered_path = DATA_PROCESSED_DIR / FILENAME_CLUSTERED_CUSTOMERS
    save_data(rfm_clustered, str(clustered_path))

    # ---- 输出摘要 ----
    logger.info("=" * 60)
    logger.info("流水线执行完成")
    logger.info("  数据: %d → %d 条订单, %d 个客户", len(df_raw), len(df_clean), len(rfm))
    logger.info("  最佳聚类数: K=%d (轮廓系数=%.4f)", best_k, cluster_results["k_evaluation"]["best_silhouette"])
    cluster_counts = rfm_clustered["Cluster"].value_counts().sort_index()
    for c_id, cnt in cluster_counts.items():
        logger.info("    群体 %d: %d 个客户 (%.1f%%)", c_id, cnt, cnt / len(rfm_clustered) * 100)
    logger.info("=" * 60)

    return {
        "df_raw": df_raw,
        "df_clean": df_clean,
        "rfm": rfm,
        "rfm_clustered": rfm_clustered,
        "cluster_results": cluster_results,
        "eda_report": eda_report,
    }


# ============================================================================
# 模式 2: AI Agent 工作流
# ============================================================================
def run_agent_mode(
    agent_name: Optional[str] = None,
    query: Optional[str] = None,
    task_description: Optional[str] = None,
    interactive: bool = False,
) -> None:
    """运行 AI Agent 工作流（智能问答/数据分析/异常检测）。

    Args:
        agent_name: 指定 Agent 名称（customer_service / data_analyst / anomaly_detector）
        query: 查询/问题文本
        task_description: 分析任务描述
        interactive: 交互模式（持续对话）
    """
    logger.info("=" * 60)
    logger.info("模式: AI Agent 工作流 (Agent)")
    logger.info("=" * 60)

    # 检查 LLM 配置
    llm_status = validate_llm_config()
    if llm_status["warnings"]:
        for w in llm_status["warnings"]:
            logger.warning(w)

    # 注册所有 Agent
    from src.agent_workflow.agent_orchestrator import (
        auto_register_all_agents,
        list_agents,
        run_agent,
    )
    auto_register_all_agents()
    available_agents = list_agents()
    logger.info("可用 Agent: %s", available_agents)

    if agent_name:
        # 指定 Agent 执行
        if agent_name not in available_agents:
            logger.error("未知 Agent: %s", agent_name)
            print(f"[ERROR] 未知 Agent: {agent_name}")
            print(f"可用: {available_agents}")
            return

        if agent_name == "customer_service":
            if not query:
                query = input("请输入客户问题: ").strip()
            result = run_agent(agent_name, query=query)
        elif agent_name == "data_analyst":
            logger.info("加载数据进行 AI 分析...")
            # 尝试加载已有的 RFM 数据
            rfm_path = DATA_PROCESSED_DIR / "rfm_features.csv"
            rfm = None
            if rfm_path.exists():
                import pandas as pd
                rfm = pd.read_csv(rfm_path)
            result = run_agent(
                agent_name,
                data_summary=f"已加载 {len(rfm)} 个客户的 RFM 数据" if rfm is not None else "",
                task_description=task_description or "生成运营分析报告",
                df_rfm=rfm,
            )
        elif agent_name == "anomaly_detector":
            result = run_agent(
                agent_name,
                monitoring_data=query or "",
                focus_areas=task_description or "订单量/客单价/物流时效",
            )
        else:
            result = run_agent(agent_name, query=query, task_description=task_description)

        if result is not None:
            print("\n" + "=" * 60)
            print(result)
            print("=" * 60)

            # 保存报告
            report_path = OUTPUT_REPORTS_DIR / f"agent_{agent_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            report_path.write_text(result, encoding="utf-8")
            logger.info("报告已保存: %s", report_path)
        else:
            print(f"\n[WARN] Agent '{agent_name}' 执行失败，请查看日志了解详情。")
    else:
        # 展示可用 Agent
        print("\n可用 AI Agent:")
        print("  1. customer_service  - 智能客服问答（RAG增强）")
        print("  2. data_analyst      - 订单/库存/物流数据分析")
        print("  3. anomaly_detector  - 运营异常检测 + 复盘报表")
        print("\n运行: python main.py agent --agent <名称> --query \"你的问题\"")
        print("示例: python main.py agent --agent customer_service --query \"如何退换货？\"")


# ============================================================================
# 模式 3: 全业务流程
# ============================================================================
def run_full_mode(
    data_path: Optional[str] = None,
    query: Optional[str] = None,
) -> dict:
    """一键运行全业务流程（Pipeline + Agent + 报表）。

    Args:
        data_path: 数据文件路径
        query: 自定义分析查询

    Returns:
        dict: 完整执行结果
    """
    logger.info("=" * 60)
    logger.info("模式: 全业务流程 (Full)")
    logger.info("=" * 60)

    results = {}

    # ---- Phase 1: 数据流水线 ----
    print("\n" + "─" * 40)
    print("Phase 1/3: 数据分析流水线")
    print("─" * 40)
    pipeline_results = run_pipeline_mode(data_path=data_path)
    results["pipeline"] = pipeline_results

    # ---- Phase 2: AI Agent 分析 ----
    print("\n" + "─" * 40)
    print("Phase 2/3: AI Agent 智能分析")
    print("─" * 40)

    from src.agent_workflow.agent_orchestrator import (
        auto_register_all_agents,
        run_agent,
    )
    auto_register_all_agents()

    # 数据摘要
    rfm = pipeline_results.get("rfm")
    rfm_clustered = pipeline_results.get("rfm_clustered")

    data_summary = f"已处理 {len(pipeline_results['df_clean'])} 条订单，" if pipeline_results.get("df_clean") is not None else ""
    if rfm is not None:
        data_summary += f"共 {len(rfm)} 个客户。"
        if rfm_clustered is not None and "Cluster" in rfm_clustered.columns:
            clusters = rfm_clustered["Cluster"].value_counts().to_dict()
            data_summary += f" 客户分群: {clusters}。"

    # 数据分析 Agent
    analyst_result = run_agent(
        "data_analyst",
        data_summary=data_summary,
        task_description=query or "综合分析客户RFM分群结果与运营策略建议",
        df_rfm=rfm_clustered,
    )
    results["analyst_report"] = analyst_result

    # 异常检测 Agent
    anomaly_result = run_agent(
        "anomaly_detector",
        monitoring_data=data_summary,
        focus_areas="订单量趋势/客户流失风险/高价值客户占比变化",
    )
    results["anomaly_report"] = anomaly_result

    # ---- Phase 3: 保存综合报表 ----
    print("\n" + "─" * 40)
    print("Phase 3/3: 生成综合报表")
    print("─" * 40)

    report_parts = []
    if analyst_result:
        report_parts.append(analyst_result)
    if anomaly_result:
        report_parts.append("\n---\n")
        report_parts.append(anomaly_result)

    if report_parts:
        report_content = "\n".join(report_parts)
        report_path = OUTPUT_REPORTS_DIR / f"full_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        report_path.write_text(report_content, encoding="utf-8")
        results["report_path"] = str(report_path)
        logger.info("综合报表已保存: %s", report_path)
        print(f"\n[INFO] 综合报表: {report_path}")

    logger.info("全业务流程完成")
    return results


# ============================================================================
# 模式 4: 初始化 RAG 知识库
# ============================================================================
def run_init_knowledge_base() -> None:
    """初始化 RAG 知识库 —— 创建默认业务知识文档并建立向量库。

    使用场景：
        首次部署时执行，将业务知识文档切片入库，
        为智能客服等 RAG Agent 提供知识支撑。
    """
    logger.info("=" * 60)
    logger.info("模式: 初始化 RAG 知识库")
    logger.info("=" * 60)

    # 1. 创建默认知识文档
    knowledge_file = DATA_KNOWLEDGE_DIR / FILENAME_BUSINESS_KNOWLEDGE
    if knowledge_file.exists():
        logger.info("知识文档已存在: %s", knowledge_file)
    else:
        from src.rag_engine.document_loader import create_business_knowledge_template
        DATA_KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
        knowledge_file.write_text(create_business_knowledge_template(), encoding="utf-8")
        logger.info("知识文档已创建: %s", knowledge_file)

    # 2. 加载文档并切片
    from src.rag_engine.document_loader import load_knowledge_documents
    try:
        documents = load_knowledge_documents(DATA_KNOWLEDGE_DIR)
        logger.info("文档切片完成: %d 个切片", len(documents))
    except Exception as e:
        logger.error("文档加载失败: %s", e)
        print(f"[ERROR] 文档加载失败: {e}")
        return

    # 3. 初始化向量库并入库
    from src.rag_engine.vector_store import init_vector_store, add_documents_to_store
    vector_store = init_vector_store()
    if vector_store is None:
        logger.error("向量库初始化失败，请检查 Embedding 模型配置")
        print("[ERROR] 向量库初始化失败。请确保：")
        print("   1. .env 文件中配置了 OPENAI_API_KEY")
        print("   2. 或安装了 langchain-huggingface 用于本地 Embedding")
        return

    try:
        add_documents_to_store(documents, vector_store=vector_store)
        logger.info("知识库初始化完成！")
        print(f"[OK] 知识库初始化完成！")
        print(f"   - 文档数量: {len(documents)} 个切片")
        print(f"   - 存储位置: {VECTOR_STORE_DIR}")
    except Exception as e:
        logger.error("文档入库失败: %s", e)
        print(f"[ERROR] 文档入库失败: {e}")


# ============================================================================
# CLI 参数解析
# ============================================================================
def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。

    Returns:
        argparse.ArgumentParser: 配置完成的解析器
    """
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="跨境电商运营AI自动化分析系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py pipeline                 # 运行数据分析流水线（默认示例数据）
  python main.py pipeline --data data/raw/raw_data.csv  # 使用外部数据
  python main.py pipeline --k-min 3 --k-max 8           # 自定义K值范围
  python main.py agent --agent customer_service --query "如何退换货？"
  python main.py agent --agent data_analyst --task "分析本月销售趋势"
  python main.py full                                   # 全业务流程一键运行
  python main.py init-kb                                # 初始化RAG知识库
        """,
    )

    subparsers = parser.add_subparsers(dest="mode", help="运行模式")

    # ---- pipeline 子命令 ----
    pipeline_parser = subparsers.add_parser(
        "pipeline", help="数据分析流水线（清洗→RFM→EDA→聚类）"
    )
    pipeline_parser.add_argument("--data", type=str, default=None,
                                  help="外部数据文件路径")
    pipeline_parser.add_argument("--sample", action="store_true",
                                  help="强制使用示例数据")
    pipeline_parser.add_argument("--k-min", type=int, default=K_RANGE_MIN,
                                  help=f"K值搜索下限 (默认: {K_RANGE_MIN})")
    pipeline_parser.add_argument("--k-max", type=int, default=K_RANGE_MAX,
                                  help=f"K值搜索上限 (默认: {K_RANGE_MAX})")
    pipeline_parser.add_argument("--no-save-model", action="store_true",
                                  help="不保存模型文件")

    # ---- agent 子命令 ----
    agent_parser = subparsers.add_parser(
        "agent", help="AI Agent 模式（智能客服/数据分析/异常检测）"
    )
    agent_parser.add_argument(
        "--agent", type=str, default=None,
        choices=["customer_service", "data_analyst", "anomaly_detector"],
        help="Agent 类型",
    )
    agent_parser.add_argument("--query", type=str, default=None,
                                help="查询/问题文本")
    agent_parser.add_argument("--task", type=str, default=None,
                                help="分析任务描述")

    # ---- full 子命令 ----
    full_parser = subparsers.add_parser(
        "full", help="全业务流程一键运行"
    )
    full_parser.add_argument("--data", type=str, default=None,
                              help="外部数据文件路径")
    full_parser.add_argument("--query", type=str, default=None,
                              help="自定义分析查询")

    # ---- init-kb 子命令 ----
    subparsers.add_parser("init-kb", help="初始化 RAG 知识库")

    return parser


# ============================================================================
# 主入口
# ============================================================================
def main() -> None:
    """主函数 —— 解析 CLI 参数并分发到对应运行模式。"""
    print_banner()

    # 确保目录结构就绪
    ensure_directories()
    logger.info("项目目录: %s", BASE_DIR)

    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "pipeline":
        # 数据分析流水线
        run_pipeline_mode(
            data_path=args.data,
            use_sample=args.sample,
            k_min=args.k_min,
            k_max=args.k_max,
            save_model_flag=not args.no_save_model,
        )

    elif args.mode == "agent":
        # AI Agent
        run_agent_mode(
            agent_name=args.agent,
            query=args.query,
            task_description=args.task,
        )

    elif args.mode == "full":
        # 全业务流程
        run_full_mode(
            data_path=args.data,
            query=args.query,
        )

    elif args.mode == "init-kb":
        # 初始化知识库
        run_init_knowledge_base()

    else:
        # 默认：显示帮助
        parser.print_help()
        print("\n[TIP] 快速开始:")
        print("  python main.py pipeline        # 一键运行数据分析流程")
        print("  python main.py init-kb         # 初始化RAG知识库")
        print("  python main.py agent --agent customer_service --query \"如何退换货？\"")
        print("  python main.py full            # 全业务流程一键运行")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[WARN] 用户中断执行")
        logger.info("用户中断执行")
        sys.exit(130)
    except Exception as e:
        logger.exception("未捕获异常: %s", e)
        print(f"\n[ERROR] 执行出错: {e}")
        print("请查看日志了解详细信息: output/logs/app.log")
        sys.exit(1)
