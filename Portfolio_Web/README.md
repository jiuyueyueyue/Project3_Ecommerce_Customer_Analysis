# AIoT 电商智能客服 — 作品集展示平台

> **三段式技术链路**: 数据清洗（数据底座）→ 意图识别（语义理解）→ RAG 对话系统（对话交互）
>
> **技术对标**: 京东京小智 · 抖音飞鸽商用智能客服平台

---

## 📋 项目简介

本作品集整合三个上下游联动的 Python 项目，构建了一套完整的电商智能客服技术演示系统：

| 项目 | 定位 | 核心能力 |
|------|------|----------|
| **Project 1** 数据清洗流水线 | 数据底座 | CSV 语料清洗、统计分析、可视化出图、RAG 数据集导出 |
| **Project 2** NLU 意图识别 | 语义理解 | 6 大意图分类、置信度输出、意图→路由策略映射 |
| **Project 3** RAG 智能客服 | 对话交互 | 知识库问答、多轮对话、意图路由、订单模拟、转人工、风控 |

## 🚀 本地启动

### 前置条件
- Python 3.8+
- 三个项目已存在于同级目录（`Project1_DataClean`、`Project2_IoT_QA_System`、`Project3_Ecommerce_Customer_Analysis`）
- Project2 已训练模型（运行过 `cd Project2_IoT_QA_System && python main.py train`）

### 安装步骤

```bash
# 1. 进入作品集目录
cd Portfolio_Web

# 2. 安装依赖
pip install -r requirements.txt

# 3. (可选) 复制环境变量配置
cp .env.example .env

# 4. 启动服务
python app.py
```

访问 **http://localhost:5000** 查看作品集首页。

### 依赖清单 (`requirements.txt`)

```
flask>=2.0.0           # Web 框架
gunicorn>=21.0.0       # 生产 WSGI 服务器
pandas>=2.0.0          # 数据处理
numpy>=1.24.0          # 数值计算
scikit-learn>=1.3.0    # 机器学习 (意图分类模型)
jieba>=0.42.0          # 中文分词
matplotlib>=3.7.0      # 可视化出图
python-dotenv>=1.0.0   # 环境变量管理
```

> **注意**: 以上为核心依赖。如需启用 LLM/RAG 完整功能（非必须，系统内置模拟降级），需额外安装 `chromadb`、`langchain`、`openai` 等包，并在 `.env` 中配置 API Key。

---

## 🌐 公网部署

### 方案 A: Render.com (推荐，免费)

1. 将三个项目 + Portfolio_Web 推送到 GitHub **公开仓库**
2. 登录 [Render Dashboard](https://dashboard.render.com)
3. 点击 **New +** → **Web Service**
4. 连接 GitHub 仓库
5. 配置:
   - **Name**: `aiot-cs-portfolio`
   - **Root Directory**: `Portfolio_Web`
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `gunicorn wsgi:app -c gunicorn_config.py`
6. 点击 **Create Web Service**

部署完成后，Render 会提供一个 `https://aiot-cs-portfolio.onrender.com` 公网链接。

> ⚠️ Render 免费计划: 15 分钟无请求会自动休眠，下次访问需要约 30 秒唤醒。

### 方案 B: PythonAnywhere

1. 注册 [PythonAnywhere](https://www.pythonanywhere.com) 账号
2. 上传整个项目目录到 `/home/<username>/`
3. 在 **Web** 标签中创建新应用:
   - **Manual configuration** → **Python 3.10+**
4. 配置:
   - **Source code**: `/home/<username>/Portfolio_Web`
   - **WSGI configuration file**: 粘贴 `deploy/pythonanywhere_wsgi.py` 的内容
   - **Static files**: URL `/static/` → `/home/<username>/Portfolio_Web/static/`
5. 在 **Files** 标签中打开 Bash，安装依赖:
   ```bash
   cd Portfolio_Web
   pip install --user -r requirements.txt
   ```
6. 点击 **Reload** 按钮

PythonAnywhere 免费账户提供 `https://<username>.pythonanywhere.com` 子域名。

### 方案 C: 其他平台

项目使用标准 Flask + Gunicorn 架构，可部署到任何支持 Python WSGI 的平台:
- **Railway** / **Fly.io** / **Heroku**: 使用 `Procfile` → `web: gunicorn wsgi:app -c gunicorn_config.py`
- **Docker**: 自建 Dockerfile 打包
- **阿里云 / 腾讯云**: 通过 Nginx + Gunicorn + Supervisor 部署

---

## 📁 目录结构

```
Portfolio_Web/
├── app.py                    # Flask 启动入口 (路由 + API + 项目导入隔离)
├── wsgi.py                   # Gunicorn WSGI 入口
├── gunicorn_config.py        # Gunicorn 生产配置
├── requirements.txt          # Python 依赖清单
├── .env.example              # 环境变量模板
│
├── templates/                # HTML 页面 (Jinja2)
│   ├── base.html             #   基础布局 + 导航栏
│   ├── home.html             #   首页 — 作品集介绍
│   ├── project1_data_clean.html  # Project1 — 数据处理
│   ├── project2_intent.html      # Project2 — 意图识别
│   └── project3_chat.html        # Project3 — 智能客服
│
├── static/                   # 静态资源
│   ├── css/style.css         #   全局样式 (响应式)
│   ├── js/
│   │   ├── main.js           #   共享工具 (Toast/API封装)
│   │   ├── project1.js       #   数据处理页逻辑
│   │   ├── project2.js       #   意图识别页逻辑
│   │   └── project3.js       #   聊天页逻辑 (多轮会话)
│   └── img/                  #   生成的图表图片
│
├── data/uploads/             # 上传文件临时存储
└── deploy/                   # 部署配置
    ├── render.yaml           #   Render Blueprint
    └── pythonanywhere_wsgi.py # PythonAnywhere WSGI
```

---

## 🔧 对接原有项目说明

`app.py` 使用 **sys.modules 隔离 + threading.Lock** 机制在单个 Flask 进程中集成三个独立项目，无需修改原有项目代码:

### 启动阶段
1. **加载 Project3 DialogueEngine** (常驻内存，用于 Chat API)
2. **加载 Project2 ModelManager + Predictor** (缓存实例)
3. **恢复 Project3 模块为默认状态**

### API 调用时
- **Project3 Chat API**: 直接调用常驻的 `chat_engine.process()`，无需 import 切换
- **Project2 Predict API**: 加锁 → 清理 sys.modules → 切换到 Project2 路径 → 调用缓存的 `p2_predictor.predict()` → 恢复 Project3 模块
- **Project1 Upload API**: 加锁 → 切换到 Project1 路径 → 动态 import `clean_corpus` + `analyze_corpus` → 恢复 Project3 模块

### 关键配置
```python
# matplotlib 使用 Agg 后端 (headless 服务器兼容)
matplotlib.use("Agg")

# 中文图表字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
```

---

## 📝 首页项目介绍文案

以下文案可直接用于网页首页或个人简历:

---

### AIoT 电商智能客服系统 — 端到端技术演示平台

本项目构建了一套完整的电商智能客服技术体系，技术架构对标京东「京小智」与抖音「飞鸽」商用智能客服平台，实现了从数据底座到对话交互的全链路技术闭环。

**核心技术链路（三段式上下游）:**

1. **数据清洗预处理流水线** — 负责四类电商业务语料的生成、差异化清洗、统计分析、可视化出图及 RAG 知识库切片导出，为下游模型训练与向量检索提供标准化数据输入。

2. **NLU 意图识别引擎** — 基于 TF-IDF 特征工程与 OneVsRest 多标签分类模型，覆盖六大电商意图类别（售前咨询、订单查询、物流追踪、售后处理、投诉纠纷、闲聊识别），输出置信度分数与下游路由策略，实现语义理解层能力。

3. **端到端 RAG 智能客服系统** — 整合 Chroma 向量检索、LLM 生成式问答、意图路由分发、任务编排执行、合规风控校验等模块，具备多轮对话上下文管理、订单模拟查询、自动转人工决策等商用级客服能力。

**技术栈:** Python · Flask · scikit-learn · pandas · NumPy · Matplotlib · LangChain · ChromaDB · jieba · Gunicorn

**项目价值:** 完整展示从数据工程、机器学习模型训练到 LLM 应用开发的全栈技术能力，体现对商用智能客服系统技术架构的深度理解与工程化实现能力。

---

## ⚠️ 常见问题

### Q: 启动后 Project2 模型未加载？
**A**: 需要先训练 Project2 模型:
```bash
cd ../Project2_IoT_QA_System
python main.py train
```
模型文件生成到 `output/models/` 后重启 Portfolio_Web。

### Q: Project3 对话回复不智能？
**A**: 默认使用模拟回复（关键词匹配）。配置 LLM API Key 后可启用真实 LLM:
1. 复制 `.env.example` 为 `.env`
2. 设置 `OPENAI_API_KEY` 或 `ANTHROPIC_API_KEY`
3. 安装可选依赖: `pip install chromadb langchain langchain-chroma openai`
4. 初始化知识库: `cd ../Project3_Ecommerce_Customer_Analysis && python main.py init`
5. 重启 Portfolio_Web

### Q: 部署后图表中文显示为方块？
**A**: 服务器缺少中文字体。解决:
- **Ubuntu/Debian**: `apt install fonts-wqy-microhei`
- **CentOS**: `yum install wqy-microhei-fonts`
- **Windows**: 已内置微软雅黑，通常无需额外配置
- **替代方案**: 修改 `app.py` 中的 `plt.rcParams["font.sans-serif"]` 字体列表

### Q: Render 免费版休眠怎么解决？
**A**: 可使用 [UptimeRobot](https://uptimerobot.com) 等免费监控工具，每 5 分钟 ping 一次服务保持活跃。

---

## 📧 联系

本项目为求职作品集演示用途，如有技术问题欢迎交流。
