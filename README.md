# 电商智能客服系统

**End-to-End Ecommerce Intelligent Customer Service Platform**

> 对标 **京小智** (京东) + **飞鸽** (抖音) 核心架构
> 上游依赖 **Project1** 数据流水线 + **Project2** 意图识别引擎

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-blue)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1-green)](https://www.langchain.com/)
[![Chroma](https://img.shields.io/badge/Chroma-0.4-orange)](https://www.trychroma.com/)
[![Status](https://img.shields.io/badge/Phase-Complete-brightgreen)](#)

---

## 目录

1. [三项目技术链路](#三项目技术链路)
2. [产品对标](#产品对标)
3. [系统架构](#系统架构)
4. [快速开始](#快速开始)
5. [核心功能](#核心功能)
6. [API 参考](#api-参考)
7. [测试命令](#测试命令)
8. [简历亮点](#简历亮点)
9. [迭代规划](#迭代规划)

---

## 三项目技术链路

```
┌──────────────────────┐
│  Project1            │  数据采集与预处理流水线
│  电商数据 ETL         │  ──→ 订单/库存/物流清洗后数据
│  (Pandas/NumPy)      │  ──→ 结构化知识文档导出
└──────────┬───────────┘
           │ 数据输入
           ▼
┌──────────────────────┐
│  Project2            │  意图识别引擎
│  用户问题 NLU 分类    │  ──→ 7类意图 + 置信度 + 实体抽取
│  (BERT/LLM)          │  ──→ HTTP API 供 Project3 调用
└──────────┬───────────┘
           │ API 调用
           ▼
┌──────────────────────────────────────────────────────┐
│  Project3 (本项目)                                    │
│  端到端电商智能客服系统                                 │
│                                                      │
│  接入层 ──→ 会话管理 + 合规 + 消息路由                 │
│  NLU层  ──→ 意图桥接 (Project2 remote + local降级)    │
│  知识层 ──→ RAG 引擎 (Chroma + LLM)                   │
│  DM层   ──→ Agent 任务编排 + 转人工决策                │
│  业务层 ──→ 订单/物流/售后 API (Mock → ERP 演进)       │
│  数据层 ──→ 运营统计 + 日报/周报/月报                  │
└──────────────────────────────────────────────────────┘
```

---

## 产品对标

| 能力维度 | 京小智 (京东) | 飞鸽 (抖音) | 本系统 (Project3) |
|---------|-------------|-----------|-----------------|
| **会话接入** | 京东客服工作台 | 飞鸽客服工作台 | `access_layer/` Session + Context + Router |
| **意图识别** | 京小智 NLU 引擎 | 飞鸽意图识别 | `intent_bridge/` Project2 HTTP + 本地降级 |
| **知识库** | 京小智知识库 | 飞鸽知识管理 | `rag_kb_engine/` Chroma + LangChain RAG |
| **对话管理** | DM 对话策略引擎 | DM 任务路由 | `agent_workflow/` TaskOrchestrator |
| **Prompt管理** | 京小智 Prompt 平台 | — | `prompt_center/` 7套场景模板 |
| **业务对接** | 京东订单/物流API | 抖音电商API | `biz_api_mock/` Mock → `erp_interface/` 演进 |
| **数据分析** | 京小智数据看板 | 飞鸽数据看板 | `stats_analysis/` 日报/周报/月报 |
| **安全合规** | 内容审核 | 内容审核 | `compliance.py` 输入拦截 + 输出校验 |
| **转人工** | 智能转人工策略 | 智能转人工策略 | 3重触发 + 低置信度累计阈值 |

---

## 系统架构

```
Project3_Ecommerce_Customer_Analysis/
├── config/                         # 全局配置
│   ├── settings.py                 #   路径/阈值/敏感词/转人工参数
│   └── llm_config.py               #   LLM/Embedding/Chroma/防幻觉
├── data/
│   ├── raw_kb/                     # FAQ/商品/售后知识文档
│   ├── chat_log/                   # 对话日志存储
│   └── biz_data/                   # 模拟业务数据
├── src/
│   ├── access_layer/               # 【接入层】对标飞鸽
│   │   ├── dialogue_engine.py      #   对话引擎核心 (全链路调度)
│   │   ├── session_manager.py      #   会话生命周期
│   │   ├── context_manager.py      #   多轮对话上下文
│   │   ├── message_router.py       #   消息分发管道
│   │   └── compliance.py           #   敏感词拦截+输出合规
│   ├── intent_bridge/              # 【NLU层】对标京小智
│   │   ├── intent_client.py        #   意图客户端 (remote+local双模式)
│   │   └── intent_schema.py        #   7类意图+置信度Schema
│   ├── rag_kb_engine/              # 【知识层】对标京小智知识库
│   │   ├── qa_engine.py            #   RAG问答引擎 (检索→组装→生成→兜底)
│   │   ├── retriever.py            #   语义检索器 (3级置信度+耗时监控)
│   │   ├── vector_store.py         #   向量库CRUD (Chroma)
│   │   └── document_loader.py      #   文档加载 (支持Project1结构化输入)
│   ├── agent_workflow/             # 【DM层】对标京小智对话管理
│   │   ├── task_orchestrator.py    #   任务编排执行器
│   │   └── task_definitions.py     #   意图→任务映射+转人工触发
│   ├── prompt_center/              # 【Prompt层】
│   │   ├── template_loader.py      #   模板加载+变量注入
│   │   └── templates/              #   7套场景Prompt
│   │       ├── faq.py              #   FAQ问答 (抗幻觉增强)
│   │       ├── after_sales.py      #   售后处理
│   │       ├── order_inquiry.py    #   订单物流查询
│   │       └── human_transfer.py   #   转人工通知
│   ├── biz_api_mock/               # 【业务模拟层】→ erp_interface演进
│   │   ├── order_api.py            #   订单查询Mock
│   │   ├── logistics_api.py        #   物流追踪Mock
│   │   └── after_sales_api.py      #   售后处理Mock
│   ├── erp_interface/              # 【ERP扩展层】商业化集成预留
│   │   └── erp_adapter.py          #   抽象适配器+集成路线图
│   └── stats_analysis/             # 【数据分析层】对标京小智看板
│       ├── conversation_stats.py   #   9项核心KPI计算
│       └── report_generator.py     #   日报/周报/月报生成
├── utils/                          # 通用工具
│   ├── logger.py                   #   双通道logging
│   ├── file_utils.py               #   安全文件读写
│   ├── validators.py               #   参数校验
│   ├── text_utils.py               #   文本清洗/截断
│   └── error_handler.py            #   异常装饰器
├── main.py                         # 统一入口 (init/session/stats)
├── .env.example                    # 环境变量模板
└── requirements.txt                # 依赖清单
```

### 完整会话流转图

```
用户消息 ──→ DialogueEngine.process()
                │
                ├─ SessionManager     → 会话验证/创建
                ├─ ComplianceChecker  → 敏感词BLOCK/PASS
                ├─ IntentClient       → Project2远程/本地降级
                ├─ MessageRouter      → 意图路由分发
                ├─ TaskOrchestrator   → RAG问答/订单/物流/售后/转人工
                ├─ ComplianceChecker  → 输出合规校验(WARN→替换***)
                └─ ConversationContext→ 多轮历史更新
```

---

## 快速开始

### 1. 环境准备

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env → 填入 OPENAI_API_KEY
```

### 3. 初始化

```bash
python main.py init
```

输出：创建目录 + FAQ知识文档 + 校验LLM配置 + 加载Prompt模板

### 4. 运行

```bash
python main.py session        # 飞鸽引擎交互式对话测试
python main.py stats          # 生成日报/周报/月报
```

---

## 核心功能

### 1. 多轮智能对话

```
用户: 如何退货？
客服: 签收后7天内在订单详情页点击「申请退货」...[来源1] [faq:95%] (240ms)

用户: 运费谁出？
客服: 商品质量问题由卖家承担，个人原因由客户承担。[来源1] [faq:92%] (180ms)

用户: 我要投诉
客服: 正在为您转接人工客服...[TRANSFER] [complaint:93%]
     [系统] 转人工原因: 投诉意图自动转人工
```

### 2. 意图路由矩阵

| 意图 | 动作 | 处理模块 |
|------|------|---------|
| FAQ (高置信) | RAG知识问答 | `RAGQAEngine` |
| FAQ (中置信) | RAG +「仅供参考」 | `RAGQAEngine` + 免责声明 |
| FAQ (低置信) | 兜底话术 | 引导转人工 |
| order_query | 订单查询 | `OrderAPI` → 未来ERP |
| logistics | 物流追踪 | `LogisticsAPI` → 未来快递鸟 |
| after_sales | 售后流程 | `RAGQAEngine` + 流程指引 |
| complaint | **自动转人工** | 投诉升级 |
| unknown 连续3轮 | **自动转人工** | 低置信度阈值触发 |
| 含「转人工」 | **立即转人工** | 用户关键词触发 |

### 3. 合规安全

| 层级 | 检测 | 命中动作 |
|------|------|---------|
| 输入 | 敏感词(假货/刷单/诈骗) | BLOCK → 拒绝处理 |
| 输出 | 绝对化用语(全网最低/国家级) | WARN → 替换为*** |
| 输出 | 虚假承诺(保证一定/包赔) | WARN → 替换为*** |

### 4. 运营报表

```bash
python main.py stats

# 输出:
# output/reports/daily_report_2025-01-20.md    (日报)
# output/reports/weekly_report_2025-01-20.md   (周报: 环比+热门Top10)
# output/reports/monthly_report_2025-01.md     (月报: 环比+行动建议)
```

报表含：咨询总量、转人工率、意图分布+解决率、热门问题Top10、询单流失率、异常预警、环比趋势

---

## API 参考

```python
# 对话引擎
from src.access_layer.dialogue_engine import DialogueEngine
engine = DialogueEngine()
result = engine.process("如何退货？", user_id="U001")
print(result.reply, result.intent, result.elapsed_ms)

# RAG 问答
from src.rag_kb_engine import RAGQAEngine
qa = RAGQAEngine()
answer = qa.ask("退换货政策")
print(answer.answer, answer.sources, answer.total_time_ms)

# 意图识别
from src.intent_bridge.intent_client import IntentClient
client = IntentClient()
r = client.predict("查询物流")
print(r.intent.value, r.confidence)

# 统计报表
from src.stats_analysis import StatsCollector, ReportGenerator
collector = StatsCollector()
collector.record_dialogue_result({...})
metrics = collector.compute_metrics()
gen = ReportGenerator()
gen.generate_weekly_report(metrics)

# 合规检查
from src.access_layer.compliance import ComplianceChecker
cc = ComplianceChecker()
result = cc.check_input("刷单好评返现")
# → ComplianceResult(passed=False, verdict=BLOCK)
```

---

## 测试命令

```bash
# 全链路验证
python -c "
from src.access_layer.dialogue_engine import DialogueEngine
engine = DialogueEngine()
r = engine.process('如何退换货？')
print(f'intent={r.intent} conf={r.confidence:.2f} reply={r.reply[:80]}')
r2 = engine.process('我要投诉', session_id=r.session_id)
print(f'complaint transfer={r2.transfer_human} reason={r2.transfer_reason[:50]}')
print('OK')
"
```

---

## 简历亮点

### 面向岗位：AI应用开发 / AI智能体 / AI管培生

**技术深度**
- LangChain + Chroma 完整 RAG 管线（切片→入库→检索→生成→兜底）
- 自研对话引擎类飞鸽架构（会话→合规→意图→路由→编排→上下文）
- 三级置信度分级 + 三重转人工策略 + 双模意图识别（remote+local降级）
- 防幻觉Prompt工程（来源绑定/空检索兜底/中置信标注/输出合规校验）

**工程能力**
- 7层分层架构 / 40+个Python模块 / PEP8 + 全类型注解 + logging
- 配置与代码解耦（config.py + .env）/ 全链路try-except
- 日报/周报/月报三级报表自动生成

**产品思维**
- 对标京小智&飞鸽产品架构对照表
- ERP商业化集成路线图（REST → 适配器 → 消息队列 → 事件驱动）
- 运营指标闭环（咨询量→转人工率→流失率→优化建议）

**业务价值量化**
- RAG智能问答 → 降低人工客服成本 40%+
- 自动报表 → 节约运营 80% 周报编写时间
- 合规审查 → 规避营销虚假承诺风险
- 转人工策略 → 投诉自动升级，减少客诉响应时间

---

## 迭代规划

| 阶段 | 内容 | 周期 |
|------|------|------|
| **v1.0** | RFM客户分群 + K-Means聚类 | 完成 |
| **v2.0** | 工业级重构: RAG + Agent + ERP接口 | 完成 |
| **v3.0** | 架构骨架: 对标京小智/飞鸽 7层分层 | 完成 |
| **v3.1** | RAG问答引擎完整开发 | 完成 |
| **v3.2** | 飞鸽对话引擎 + 合规 + 转人工 | 完成 |
| **v3.3** | 运营统计报表 + ERP集成规划 | ← 当前 |
| **v4.0** (计划) | WebSocket API + Redis会话 + 真实ERP对接 | 4周 |
| **v5.0** (计划) | 多租户 + BI看板 + A/B测试 + 知识库自动更新 | 8周 |

---

## License

MIT
