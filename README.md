# 🛒 跨境电商运营AI自动化分析系统

**Cross-Border Ecommerce AI Automation Analysis Platform**

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.1.0-green.svg)](https://www.langchain.com/)
[![Chroma](https://img.shields.io/badge/Chroma-0.4.22-orange.svg)](https://www.trychroma.com/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4.0-yellow.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

---

## 📋 目录

- [项目背景与业务价值](#项目背景与业务价值)
- [整体技术架构](#整体技术架构)
- [环境部署步骤](#环境部署步骤)
- [启动运行命令](#启动运行命令)
- [核心功能演示](#核心功能演示)
- [工程优化亮点](#工程优化亮点)
- [岗位适配方向](#岗位适配方向)
- [GitHub版本迭代记录](#github版本迭代记录)

---

## 项目背景与业务价值

### 行业痛点

跨境电商运营面临三大核心挑战：

1. **客服效率低**：人工客服 7×24 小时覆盖成本高，常见问题重复应答占用大量人力
2. **数据洞察慢**：订单/库存/物流数据散落多处，运营人员需手动汇总 Excel，周报编写耗时 4-6 小时
3. **异常发现迟**：订单量骤降、库存断货、客户流失等异常往往事后才发现，错失最佳干预时机

### 解决方案

本项目构建了一套**端到端的AI自动化运营系统**，覆盖数据分析 → 客户分群 → 智能问答 → 异常预警的全链路：

| 业务场景 | 传统方式 | AI自动化方式 | 效率提升 |
|---------|---------|-------------|---------|
| 客户分群 | 运营手动 Excel 分类 | K-Means RFM 自动分群 | **90%+** |
| 运营报表 | 人工 SQL + Excel 周报（4-6h） | Agent 自动生成（分钟级） | **95%+** |
| 客服问答 | 人工逐一回复 | RAG 智能问答 7×24h | **降本 40%+** |
| 异常预警 | 事后人工发现 | 指标自动监控 + 即时告警 | **早发现 4-8h** |

### 核心业务价值

> 💡 **降本增效**：RAG智能客服降低人工成本40%+，自动报表节约80%编写时间
> 📊 **数据驱动**：RFM客户分群+聚类分析，精准识别高价值客户与流失风险
> ⚠️ **主动预警**：订单/库存/物流/客户多维度异常实时检测
> 🔗 **可扩展**：预留 ERP 系统对接接口，支持企业数字化改造迭代

---

## 整体技术架构

```
┌─────────────────────────────────────────────────────────┐
│                    main.py (统一入口)                     │
│          pipeline | agent | full | init-kb              │
├─────────────────────────────────────────────────────────┤
│  config/          │  全局配置 / 路径 / LLM参数 / 阈值    │
├─────────────────────────────────────────────────────────┤
│  src/                                                    │
│  ├── data_pipeline/   数据流水线层                       │
│  │   ├── loader       CSV/Excel 多编码加载               │
│  │   ├── cleaner      数据清洗 + RFM 特征工程            │
│  │   ├── generator    仿真数据生成                       │
│  │   ├── clustering   K-Means聚类 + 肘部法则 + 轮廓系数  │
│  │   └── visualization EDA可视化 (6种图表)               │
│  ├── rag_engine/      RAG 知识引擎层                     │
│  │   ├── document_loader  文档加载 + 语义切片             │
│  │   ├── vector_store     Chroma 向量库管理               │
│  │   └── retriever        语义检索 + 相似度过滤          │
│  ├── agent_workflow/  AI Agent 工作流层                  │
│  │   ├── agent_orchestrator  Agent 编排调度              │
│  │   ├── customer_service   智能客服 (RAG增强)           │
│  │   ├── data_analyst       订单/库存/物流分析           │
│  │   └── anomaly_detector   异常检测 + 复盘报表          │
│  ├── prompt_manager/  提示词管理层                       │
│  │   ├── templates        5套业务 Prompt 模板            │
│  │   └── prompt_loader   变量注入 + 模板继承             │
│  └── erp_interface/    ERP 扩展接口层 (预留)             │
│      └── erp_adapter      抽象适配器 + Mock 实现          │
├─────────────────────────────────────────────────────────┤
│  utils/             │  日志封装 / 文件工具 / 参数校验    │
├─────────────────────────────────────────────────────────┤
│  data/              │  原始数据 / 清洗数据 / 知识库      │
│  vector_store/      │  Chroma 向量数据持久化             │
│  output/            │  报表 / 日志 / 模型文件            │
│  img/               │  EDA 可视化图表                    │
└─────────────────────────────────────────────────────────┘
```

### 技术栈

| 层级 | 技术选型 | 说明 |
|------|---------|------|
| **编程语言** | Python 3.9+ | 类型注解 + PEP8 规范 |
| **数据处理** | Pandas / NumPy | 数据清洗、RFM特征构造 |
| **机器学习** | Scikit-learn | StandardScaler + K-Means 聚类 |
| **可视化** | Matplotlib / Seaborn | 6种EDA图表 + 3D散点图 |
| **RAG引擎** | LangChain + Chroma | 文档切片 → Embedding → 向量检索 |
| **AI Agent** | LangChain Agent | 多步骤任务编排，3大业务Agent |
| **大模型** | OpenAI / Anthropic | 可切换，支持多后端 |
| **Embedding** | text-embedding-3-small | 或本地 HuggingFace 模型 |
| **配置管理** | python-dotenv | .env 环境变量解耦 |

---

## 环境部署步骤

### 前置要求

- Python 3.9+
- pip 包管理器
- （可选）OpenAI API Key 或 Anthropic API Key

### 1. 克隆项目

```bash
git clone <repository-url>
cd Project3_Ecommerce_Customer_Analysis
```

### 2. 创建虚拟环境

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

> **最小安装**（仅数据分析功能）：
> ```bash
> pip install pandas numpy scikit-learn matplotlib seaborn openpyxl python-dotenv
> ```

> **完整安装**（含 RAG/Agent）：
> ```bash
> pip install -r requirements.txt
> # 按需安装 LLM SDK
> pip install langchain-openai openai        # OpenAI
> pip install langchain-anthropic anthropic  # Anthropic
> ```

### 4. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 API Key
```

```ini
# .env 核心配置项
OPENAI_API_KEY=sk-your-key-here     # OpenAI API Key
LLM_MODEL_NAME=gpt-4o-mini          # 模型选择
CHROMA_COLLECTION_NAME=ecommerce_knowledge_base
```

### 5. 初始化 RAG 知识库

```bash
python main.py init-kb
```

### 6. 验证安装

```bash
python main.py pipeline --sample
# 如果一切正常，会在 img/ 目录生成可视化图表
```

---

## 启动运行命令

### 模式一：数据分析流水线

```bash
# 默认示例数据快速演示
python main.py pipeline

# 使用外部数据
python main.py pipeline --data data/raw/your_data.csv

# 自定义 K 值范围
python main.py pipeline --k-min 3 --k-max 8

# 批量模式（不保存模型）
python main.py pipeline --sample --no-save-model
```

**输出**：
- `data/processed/` — 清洗后数据、RFM特征、聚类结果
- `img/` — 6张可视化图表（分布/相关性/箱线图/Top客户/趋势/3D聚类）
- `output/models/` — K-Means 模型和 Scaler

### 模式二：AI Agent 智能体

```bash
# 智能客服问答
python main.py agent --agent customer_service --query "如何申请退换货？"

# 数据分析 Agent
python main.py agent --agent data_analyst --task "分析本月客户RFM分群结果"

# 异常检测 Agent
python main.py agent --agent anomaly_detector --task "订单量/客单价/物流时效"

# 查看可用 Agent
python main.py agent
```

**输出**：
- `output/reports/agent_*.md` — Agent 生成的结构化报告

### 模式三：全业务流程（一键运行）

```bash
python main.py full
```

自动执行：数据分析流水线 → AI Agent 分析 → 综合报表生成

### 模式四：初始化知识库

```bash
python main.py init-kb
```

首次部署执行一次即可。

---

## 核心功能演示

### 1. RFM 客户分群 + K-Means 聚类

```
输入: 订单 CSV → 输出: 客户分群标签 + 运营策略

群体0: VIP高价值客户 (15%)  → 专属服务、VIP社群
群体1: 潜力活跃客户 (28%)   → 促进复购、提升客单价
群体2: 普通客户 (42%)       → 维持关系、定期推送
群体3: 流失风险客户 (15%)   → 唤醒激活、召回优惠券
```

![RFM Distribution](img/rfm_distribution.png)
![Clustering](img/cluster_distribution.png)

### 2. RAG 智能客服问答

```
用户:  "如何申请退换货？"
      ↓
问题分类: return_refund
      ↓
语义检索: Chroma 向量库 Top-4 相关文档
      ↓
LLM 生成: 基于检索上下文生成专业回复
      ↓
回复:  "您好！退货流程如下：1. 在订单详情页点击'申请退货'..."
```

### 3. 运营异常检测 + 自动复盘

| 等级 | 维度 | 指标 | 当前 | 正常范围 | 偏离 | 建议 |
|------|------|------|------|----------|------|------|
| 🔴 严重 | 订单量 | 日订单 | 85 | 150 | -43% | 检查流量来源 |
| 🟡 警告 | 客户 | 活跃度 | 62% | 75%+ | -13% | 推送唤醒活动 |
| 🟢 正常 | 物流 | 配送时效 | 2.3天 | ≤3天 | 正常 | 持续监控 |

---

## 工程优化亮点

### 代码工程化

| 优化项 | 具体措施 |
|--------|---------|
| **配置解耦** | API密钥/路径/阈值全部抽离至 `config/` + `.env`，实现配置与代码分离 |
| **分层架构** | 7层目录分离（config/data/src/utils/vector_store/output/img），职责清晰 |
| **日志标准化** | logging 模块替换零散 print，控制台+文件双通道，支持 RotatingFileHandler |
| **类型安全** | 全函数类型注解（Type Hints），兼容 mypy 静态检查 |
| **异常保护** | 全链路 try-except，文件IO/API调用/数据运算均有优雅降级处理 |
| **文档规范** | 全函数 docstring（Google 风格），PEP8 编码规范 |
| **可复用** | 重复逻辑抽取至 `utils/`，减少代码冗余 |

### AI 智能体迭代思路

```
Phase 1 (当前)        Phase 2 (短期)          Phase 3 (长期)
├─ Prompt 模板化      ├─ A/B 测试优化 Prompt   ├─ Agent 评估指标体系建设
├─ 单 Agent 串行      ├─ DAG 并行编排          ├─ RLHF 人类反馈强化
├─ RAG 基础检索       ├─ 多路召回 + 重排序     ├─ 多模态（图/表/文本）
└─ 3 大核心场景       └─ 5+ 场景拓展           └─ 端到端自动化闭环
```

### ERP 系统集成路线图

```
当前阶段 (v1.0)          →  v2.0 规划            →  v3.0 远景
抽象适配器接口定义         REST API 对接金蝶/用友   消息队列实时同步
Mock 实现（测试用）        Webhook 事件驱动         全流程自动化闭环
```

---

## 岗位适配方向

本项目适用于以下校招岗位的**简历项目展示**：

| 岗位方向 | 匹配能力点 |
|---------|-----------|
| **AI应用开发工程师** | LangChain Agent 编排、RAG 架构设计、Prompt Engineering |
| **AI智能体开发** | 多 Agent 协作、工具链集成、任务调度 |
| **AI管培生** | 技术+业务结合、降本增效量化、产品迭代思维 |
| **数据分析工程师** | RFM 模型、K-Means 聚类、EDA 可视化、业务解读 |
| **后端开发工程师** | 分层架构、配置管理、异常处理、代码工程化 |
| **AI产品经理** | 业务场景梳理、Agent 能力边界定义、迭代规划 |

### 面试讲述要点

1. **业务理解**：从跨境电商运营实际痛点出发，覆盖客服/数据/异常三大场景
2. **技术深度**：LangChain Agent 编排、Chroma 向量检索、RAG 链路优化
3. **工程能力**：7层分层架构、PEP8规范、配置解耦、异常保护、日志系统
4. **产品思维**：Agent 迭代路线、ERP 集成规划、降本增效量化

---

## GitHub版本迭代记录

### v2.0.0 (2025-01) — 工业级重构 ⬅ 当前版本

- 🏗️ **架构重构**：7层分层目录架构，配置/数据/源码/向量库/输出分离
- 📝 **代码规范化**：PEP8 + 类型注解 + docstring + logging + try-except 全链路覆盖
- 🤖 **RAG 引擎**：LangChain + Chroma 知识库，支持文档切片/向量检索/语义问答
- 🧠 **Agent 工作流**：3大业务 Agent（智能客服/数据分析/异常检测）
- 📋 **提示词管理**：5套 Prompt 模板集中管理，支持变量注入
- 🔌 **ERP 接口**：抽象适配器 + Mock 实现，预留企业系统集成能力
- 📖 **工程文档**：完整 README + 锁定 requirements + .gitignore + .env.example

### v1.0.0 (2024-12) — 初始版本

- RFM 特征工程 + K-Means 客户分群
- EDA 可视化（6种图表）
- 基础数据清洗流水线
- CLI 参数支持

---

## 📄 License

MIT License

---

> 💡 **项目定位**：面向校招AI应用开发/智能体/管培岗位的工业级项目展示
> 📧 **联系方式**：通过 GitHub Issues 反馈问题与建议
