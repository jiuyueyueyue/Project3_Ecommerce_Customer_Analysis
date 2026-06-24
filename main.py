"""
main.py
=======
电商智能客服系统 —— Project3 统一启动入口。

运行模式：
    python main.py init             初始化知识库 + 创建默认配置
    python main.py session          启动交互式会话测试
    python main.py stats            生成运营统计报表
    python main.py --help           查看帮助

项目定位：
    端到端电商智能客服系统（对标京小智/飞鸽）
    上游依赖: Project1 数据流水线 + Project2 意图识别引擎

架构分层：
    access_layer   → 会话管理 / 上下文维护 / 消息路由
    intent_bridge  → 对接 Project2 意图识别引擎
    rag_kb_engine  → RAG 知识库向量构建 / 检索匹配
    agent_workflow → 智能体任务调度工作流
    prompt_center  → 多场景提示词管理
    biz_api_mock   → 订单 / 物流 / 售后模拟接口
    stats_analysis → 对话统计 / 报表生成
"""
import argparse
import sys
from pathlib import Path

# ============================================================================
# 项目根路径
# ============================================================================
_BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_BASE_DIR))

# ============================================================================
# 日志系统（最先）
# ============================================================================
from utils.logger import setup_logger

logger = setup_logger("main")

# ============================================================================
# 配置
# ============================================================================
from config.settings import (
    BASE_DIR,
    ensure_directories,
)
from config.llm_config import validate_llm_config


def print_banner() -> None:
    """打印项目启动横幅。"""
    banner = r"""
  ____  _           _     ____             _
 / ___|| |_ _   _  | |_  / ___|  ___  _ __| |_ ___ _ __
 \___ \| __| | | | | __| \___ \ / _ \| '__| __/ _ \ '__|
  ___) | |_| |_| | | |_   ___) | (_) | |  | ||  __/ |
 |____/ \__|\__,_|_|\__| |____/ \___/|_|   \__\___|_|

 ===========================================================
  Project3: 电商智能客服系统 (Ecommerce CS Platform)
  对标: 京小智 / 飞鸽  |  架构: 接入层→NLU→DM→知识库
 ===========================================================
"""
    print(banner)


def run_init() -> None:
    """初始化模式：创建知识库 + 校验配置。"""
    logger.info("模式: 系统初始化")

    # 1. 确保目录
    dirs = ensure_directories()
    logger.info("目录结构就绪: %d 个目录", len(dirs))

    # 2. 校验 LLM 配置
    status = validate_llm_config()
    if status["warnings"]:
        for w in status["warnings"]:
            logger.warning(w)

    # 3. 创建默认知识文档
    try:
        from src.rag_kb_engine.document_loader import create_default_knowledge_files
        files = create_default_knowledge_files()
        if files:
            logger.info("默认知识文档已创建: %s", [f.name for f in files])
        else:
            logger.info("知识文档已存在，跳过创建")
    except Exception as e:
        logger.error("知识文档创建失败: %s", e)

    # 4. 加载 Prompt 模板
    try:
        from src.prompt_center.template_loader import auto_load_all_templates
        count = auto_load_all_templates()
        logger.info("Prompt 模板加载完成: %d 个", count)
    except Exception as e:
        logger.error("Prompt 模板加载失败: %s", e)

    # 5. 向量库初始化提示
    logger.info("提示: 执行 'python main.py build-index' 构建向量索引（需配置 API Key）")

    print("\n[OK] 系统初始化完成")
    print(f"   - 项目目录: {BASE_DIR}")
    print(f"   - 知识库:   data/raw_kb/")
    print(f"   - 配置文件: .env (请从 .env.example 复制并配置)")


def run_session() -> None:
    """交互式会话测试模式 —— 飞鸽对话引擎全链路演示。

    演示内容:
        - 多轮连续对话上下文记忆
        - 意图自动识别(本地关键词分类器)
        - 意图路由分发(RAG问答 / 订单查询 / 物流追踪 / 售后)
        - 敏感词拦截 + 输出合规校验
        - 自动转人工策略(投诉/连续低置信度/用户主动要求)
    """
    logger.info("模式: 交互式会话测试（飞鸽引擎）")

    from src.access_layer.dialogue_engine import DialogueEngine

    engine = DialogueEngine()
    sid = ""  # 让引擎自动创建会话

    print("\n" + "=" * 60)
    print("  电商智能客服 - 对话测试（飞鸽引擎全链路）")
    print("=" * 60)
    print("  命令: quit=退出  reset=重置会话  info=会话信息")
    print("        stats=统计  human=模拟转人工  help=可测意图")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("用户: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n会话结束")
            break

        if not user_input:
            continue

        # 控制命令
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "reset":
            if sid:
                engine.reset_session(sid)
                sid = ""
            print("[系统] 会话已重置\n")
            continue
        if user_input.lower() == "info":
            if sid:
                info = engine.get_session_info(sid)
                print(f"[系统] sid={sid} turn={info['turn_count']} "
                      f"transferred={info['transferred']} "
                      f"low_conf={info['low_conf_count']}\n")
            else:
                print("[系统] 暂无活跃会话\n")
            continue
        if user_input.lower() == "stats":
            stats = engine.get_stats()
            print(f"[系统] 活跃会话={stats['active_sessions']} "
                  f"转人工={stats['transferred_sessions']} "
                  f"消息={stats['total_logged_messages']}\n")
            continue
        if user_input.lower() == "human":
            user_input = "我要转人工"
        if user_input.lower() == "help":
            print("可测试场景:")
            print("  售前FAQ:    如何退换货 / 支持哪些支付方式 / 运费谁承担")
            print("  订单查询:    查询我的订单 / 订单号 INV123")
            print("  物流追踪:    我的快递到哪了 / 物流单号")
            print("  售后投诉:    我要投诉 / 商品有质量问题")
            print("  转人工:      转人工 / human")
            print("  合规拦截:    刷单 好评返现 (敏感词测试)")
            print("  闲聊:       你好 / 谢谢 / 再见\n")
            continue

        # 调用对话引擎
        result = engine.process(user_input, session_id=sid, user_id="test_user")
        sid = result.session_id

        # 输出结果
        intent_tag = f"[{result.intent}:{result.confidence:.0%}]"
        time_tag = f"({result.elapsed_ms:.0f}ms)"
        flags = []
        if result.transfer_human:
            flags.append("TRANSFER")
        if result.compliance_blocked:
            flags.append("BLOCKED")
        if result.consecutive_low > 1:
            flags.append(f"LOWx{result.consecutive_low}")
        flag_str = " |".join(flags) if flags else ""

        print(f"客服: {result.reply}")
        if flag_str:
            print(f"      [{flag_str}] {intent_tag} {time_tag}")
        else:
            print(f"      {intent_tag} {time_tag}")
        print()

        # 转人工后自动结束
        if result.transfer_human and result.transfer_reason:
            print(f"[系统] 转人工原因: {result.transfer_reason}")
            print("[系统] 输入 'reset' 可重新开始\n")

    # 清理
    if sid:
        engine.close_session(sid)
    logger.info("会话测试结束")


def run_stats() -> None:
    """生成运营统计报表 —— 日报 / 周报 / 月报。"""
    logger.info("模式: 运营统计报表")

    from src.stats_analysis.conversation_stats import StatsCollector
    from src.stats_analysis.report_generator import ReportGenerator

    collector = StatsCollector()

    # 模拟完整运营数据（对标京小智看板 KPI）
    mock_results = [
        # FAQ 高命中
        {"session_id":"s1","user_message":"如何退换货？","intent":"faq","confidence":0.95,"transfer_human":False,"elapsed_ms":240},
        {"session_id":"s2","user_message":"支持哪些支付方式？","intent":"faq","confidence":0.92,"transfer_human":False,"elapsed_ms":180},
        {"session_id":"s3","user_message":"运费谁承担？","intent":"faq","confidence":0.88,"transfer_human":False,"elapsed_ms":210},
        {"session_id":"s4","user_message":"怎么联系客服？","intent":"faq","confidence":0.91,"transfer_human":False,"elapsed_ms":190},
        {"session_id":"s5","user_message":"多久能收到货？","intent":"faq","confidence":0.87,"transfer_human":False,"elapsed_ms":205},
        # FAQ 低命中（流失）
        {"session_id":"s6","user_message":"你们CEO是谁？","intent":"faq","confidence":0.30,"transfer_human":False,"elapsed_ms":50},
        # 订单查询
        {"session_id":"s7","user_message":"查询订单INV123","intent":"order_query","confidence":0.85,"transfer_human":False,"elapsed_ms":150},
        {"session_id":"s8","user_message":"我的订单到哪了","intent":"order_query","confidence":0.82,"transfer_human":False,"elapsed_ms":160},
        # 物流
        {"session_id":"s9","user_message":"物流进度查询","intent":"logistics","confidence":0.88,"transfer_human":False,"elapsed_ms":140},
        {"session_id":"s10","user_message":"快递什么时候到","intent":"logistics","confidence":0.84,"transfer_human":False,"elapsed_ms":155},
        # 投诉 → 转人工
        {"session_id":"s11","user_message":"我要投诉商家卖假货","intent":"complaint","confidence":0.93,"transfer_human":True,"transfer_reason":"投诉意图自动转人工","elapsed_ms":80},
        {"session_id":"s12","user_message":"找你们领导来","intent":"complaint","confidence":0.78,"transfer_human":True,"transfer_reason":"投诉意图自动转人工","elapsed_ms":75},
        # 用户主动要转人工
        {"session_id":"s13","user_message":"转人工客服","intent":"faq","confidence":0.70,"transfer_human":True,"transfer_reason":"用户主动要求转人工","elapsed_ms":60},
        # 低置信度 → 流失
        {"session_id":"s14","user_message":"emmm","intent":"unknown","confidence":0.10,"transfer_human":False,"elapsed_ms":30},
        {"session_id":"s15","user_message":"...","intent":"unknown","confidence":0.05,"transfer_human":False,"elapsed_ms":25},
        # 闲聊
        {"session_id":"s16","user_message":"你好","intent":"chitchat","confidence":0.95,"transfer_human":False,"elapsed_ms":80},
        {"session_id":"s17","user_message":"谢谢","intent":"chitchat","confidence":0.95,"transfer_human":False,"elapsed_ms":70},
    ]

    for r in mock_results:
        collector.record_dialogue_result(r)

    # 计算指标
    metrics = collector.compute_metrics()
    gen = ReportGenerator()

    # 生成三级报表
    daily_path = gen.generate_daily_report(metrics)
    weekly_path = gen.generate_weekly_report(metrics)
    monthly_path = gen.generate_monthly_report(metrics)

    print(f"\n[OK] 报表已生成:")
    print(f"  日报: {daily_path}")
    print(f"  周报: {weekly_path}")
    print(f"  月报: {monthly_path}")
    print(f"\n核心指标:")
    print(f"  咨询总量:     {metrics.total_sessions} 次")
    print(f"  转人工率:     {metrics.transfer_rate}%")
    print(f"  FAQ 命中率:   {metrics.faq_hit_rate}%")
    print(f"  流失率:       {metrics.inquiry_loss_rate}%")
    print(f"  热门问题 Top3:")
    for i, q in enumerate(metrics.hot_questions[:3], 1):
        print(f"    {i}. {q.question[:40]} ({q.count}次)")


def build_parser() -> argparse.ArgumentParser:
    """构建 CLI 参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="电商智能客服系统 - Project3 (对标京小智/飞鸽)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  python main.py init             初始化系统（首次运行）
  python main.py session          交互式会话测试
  python main.py stats            生成运营统计报表
  python main.py --help           查看帮助
        """,
    )

    subparsers = parser.add_subparsers(dest="mode", help="运行模式")

    subparsers.add_parser("init", help="初始化系统（创建知识库+校验配置）")
    subparsers.add_parser("session", help="交互式会话测试")
    subparsers.add_parser("stats", help="生成运营统计报表")

    return parser


def main() -> None:
    """主函数。"""
    print_banner()
    ensure_directories()

    parser = build_parser()
    args = parser.parse_args()

    if args.mode == "init":
        run_init()
    elif args.mode == "session":
        run_session()
    elif args.mode == "stats":
        run_stats()
    else:
        parser.print_help()
        print("\n[TIP] 快速开始:")
        print("  python main.py init       # 初始化系统")
        print("  python main.py session    # 交互式测试")
        print("  python main.py stats      # 生成报表")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[WARN] 用户中断执行")
        sys.exit(130)
    except Exception as e:
        logger.exception("未捕获异常: %s", e)
        print(f"\n[ERROR] 执行出错: {e}")
        print("请查看日志: output/logs/app.log")
        sys.exit(1)
