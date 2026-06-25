"""
Portfolio Web — AIoT 电商智能客服作品集展示平台
==================================================
三段式技术链路:
  Project1: 数据清洗预处理流水线 (数据底座)
  Project2: NLU 意图识别引擎 (语义理解)
  Project3: 端到端 RAG 智能客服系统 (对话交互)

技术对标: 京东京小智、抖音飞鸽商用智能客服平台

Usage:
    python app.py              # 开发模式
    gunicorn wsgi:app -c gunicorn_config.py  # 生产部署
"""

import logging
import os
import shutil
import sys
import threading
import traceback
import uuid
from pathlib import Path

# ═══════════════════════════════════════════════════════════════════
# 必须在任何 matplotlib 导入之前设置后端 (headless 服务器兼容)
# ═══════════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# 中文字体配置（防止图表中文乱码）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

from flask import Flask, render_template, request, jsonify, send_from_directory, current_app

# ═══════════════════════════════════════════════════════════════════
# 路径常量
# ═══════════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).resolve().parent
PROJECT1_ROOT = BASE_DIR.parent / "Project1_DataClean"
PROJECT2_ROOT = BASE_DIR.parent / "Project2_IoT_QA_System"
PROJECT3_ROOT = BASE_DIR.parent / "Project3_Ecommerce_Customer_Analysis"

# 易冲突的包名前缀（三个项目各有自己的 config/ utils/ src/）
_VOLATILE_PREFIXES = ("config", "utils", "src")

_project_lock = threading.Lock()

# ═══════════════════════════════════════════════════════════════════
# sys.modules / sys.path 隔离工具
# ═══════════════════════════════════════════════════════════════════
def _clean_volatile_modules():
    """从 sys.modules 中移除三个项目的公共模块缓存"""
    for key in list(sys.modules.keys()):
        for prefix in _VOLATILE_PREFIXES:
            if key == prefix or key.startswith(prefix + "."):
                del sys.modules[key]
                break


def _set_project_path(project_root: Path):
    """将指定项目根目录置为 sys.path[0]"""
    p = str(project_root.resolve())
    sys.path = [x for x in sys.path if x != p]
    sys.path.insert(0, p)


# ═══════════════════════════════════════════════════════════════════
# Flask 应用初始化
# ═══════════════════════════════════════════════════════════════════
app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "portfolio-demo-secret-2024")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("portfolio")

# ═══════════════════════════════════════════════════════════════════
# 启动加载: Project3 (常驻) + Project2 (缓存)
# ═══════════════════════════════════════════════════════════════════

# Phase 1: 加载 Project3 DialogueEngine（常驻内存）
log.info("=" * 50)
log.info("  启动加载 Project3: 端到端智能客服引擎")
log.info("=" * 50)

_set_project_path(PROJECT3_ROOT)

# 先加载 .env (如果存在)
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT3_ROOT / ".env", override=False)
except ImportError:
    pass

from src.access_layer.dialogue_engine import DialogueEngine  # noqa: E402

chat_engine = DialogueEngine()
log.info("  Project3 DialogueEngine 加载完成 ✓")

# Phase 2: 加载 Project2 模型到内存
log.info("-" * 50)
log.info("  启动加载 Project2: NLU 意图识别模型")
log.info("-" * 50)

_clean_volatile_modules()
_set_project_path(PROJECT2_ROOT)

# 加载 Project2 的 .env
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT2_ROOT / ".env", override=False)
except ImportError:
    pass

from src.inference.model_manager import ModelManager  # noqa: E402
from src.inference.predictor import Predictor  # noqa: E402

# 使用绝对路径构造 ModelManager（Project2 的 settings 使用相对路径，
# CWD 是 Portfolio_Web 会导致路径解析错误）
p2_model_dir = PROJECT2_ROOT / "output" / "models"
p2_model_manager = ModelManager(
    model_path=p2_model_dir / "best_model_model.pkl",
    vectorizer_path=p2_model_dir / "best_model_vectorizer.pkl",
    mlb_path=p2_model_dir / "best_model_mlb.pkl",
)
p2_predictor = None
p2_model_loaded = False
p2_model_error = ""

try:
    p2_model_manager.load()
    if p2_model_manager.is_ready():
        p2_predictor = Predictor(p2_model_manager, default_threshold=0.3, default_max_labels=5)
        p2_model_loaded = True
        labels = p2_model_manager.get_labels()
        log.info(f"  Project2 模型加载成功 ✓  意图类别: {len(labels)} 个")
    else:
        p2_model_error = "模型状态异常"
        log.warning(f"  Project2 模型加载失败: {p2_model_error}")
except Exception as e:
    p2_model_error = str(e)
    log.warning(f"  Project2 模型加载失败: {e}")
    log.warning("  → 前端将显示训练指引，仍可访问页面")

# Phase 3: 恢复 Project3 为常驻模块
_clean_volatile_modules()
_set_project_path(PROJECT3_ROOT)

# 重新填充 Project3 的 config/utils（供 DialogueEngine 内部可能的后续使用）
import config as _p3_config  # noqa: E402, F811
import utils as _p3_utils    # noqa: E402, F811

log.info("-" * 50)
log.info("  启动完成。访问 http://localhost:5000 查看作品集")
log.info("=" * 50)


# ═══════════════════════════════════════════════════════════════════
# 页面路由
# ═══════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    """首页 — 作品集介绍"""
    return render_template("home.html", active_page="home")


@app.route("/project1")
def project1_page():
    """Project1 — 数据清洗流水线"""
    return render_template("project1_data_clean.html", active_page="project1")


@app.route("/project2")
def project2_page():
    """Project2 — 意图识别引擎"""
    return render_template("project2_intent.html", active_page="project2")


@app.route("/project3")
def project3_page():
    """Project3 — 智能客服对话"""
    return render_template("project3_chat.html", active_page="project3")


# ═══════════════════════════════════════════════════════════════════
# Project3 API — 智能客服对话 (常驻模块，无需 import 切换)
# ═══════════════════════════════════════════════════════════════════

@app.route("/api/project3/chat", methods=["POST"])
def project3_chat():
    """处理一轮对话"""
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    session_id = (data.get("session_id") or "").strip()
    user_id = (data.get("user_id") or "anonymous").strip()

    if not user_message:
        return jsonify({"error": "消息不能为空"}), 400

    try:
        result = chat_engine.process(
            user_message=user_message,
            session_id=session_id,
            user_id=user_id,
        )
        return jsonify(result.to_dict())
    except Exception as e:
        current_app.logger.error(f"Chat error: {traceback.format_exc()}")
        return jsonify({
            "error": str(e),
            "reply": "抱歉，系统处理您的消息时出现异常，请稍后再试。",
            "session_id": session_id,
        }), 500


@app.route("/api/project3/reset", methods=["POST"])
def project3_reset():
    """重置会话"""
    data = request.get_json(silent=True) or {}
    session_id = (data.get("session_id") or "").strip()
    if session_id:
        try:
            chat_engine.reset_session(session_id)
        except Exception:
            pass
    return jsonify({"ok": True, "new_session_id": ""})


@app.route("/api/project3/health", methods=["GET"])
def project3_health():
    """Project3 引擎状态"""
    try:
        stats = chat_engine.get_stats()
        return jsonify({
            "status": "ok",
            "stats": stats,
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


# ═══════════════════════════════════════════════════════════════════
# Project2 API — 意图识别 (需要 import 隔离)
# ═══════════════════════════════════════════════════════════════════

@app.route("/api/project2/health", methods=["GET"])
def project2_health():
    """Project2 模型状态"""
    label_count = 0
    labels = []
    if p2_model_loaded and p2_model_manager.is_ready():
        try:
            _labels = p2_model_manager.get_labels()
            labels = list(_labels) if _labels else []
            label_count = len(labels)
        except Exception:
            pass

    return jsonify({
        "model_loaded": p2_model_loaded,
        "error": p2_model_error if not p2_model_loaded else "",
        "label_count": label_count,
        "labels": labels,
        "training_command": "cd Project2_IoT_QA_System && python main.py train",
    })


@app.route("/api/project2/predict", methods=["POST"])
def project2_predict():
    """意图识别预测"""
    if not p2_model_loaded or p2_predictor is None:
        return jsonify({
            "error": "模型未加载，请先训练模型",
            "hint": "cd Project2_IoT_QA_System && python main.py train",
            "results": [],
            "input": "",
        }), 503

    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    threshold = float(data.get("threshold", 0.3))

    if not text:
        return jsonify({"error": "请输入文本", "results": [], "input": ""}), 400

    with _project_lock:
        _clean_volatile_modules()
        _set_project_path(PROJECT2_ROOT)
        try:
            results = p2_predictor.predict(text, threshold=threshold, max_labels=5)
        finally:
            _clean_volatile_modules()
            _set_project_path(PROJECT3_ROOT)
            import config as _p3c  # noqa: F401, F811
            import utils as _p3u    # noqa: F401, F811

    return jsonify({
        "results": results,
        "input": text,
        "threshold": threshold,
    })


# ═══════════════════════════════════════════════════════════════════
# Project1 API — 数据清洗分析 (需要 import 隔离)
# ═══════════════════════════════════════════════════════════════════

@app.route("/api/project1/upload", methods=["POST"])
def project1_upload():
    """上传 CSV → 清洗 → 统计分析 → 返回结果 + 图表"""
    file = request.files.get("file")
    if not file or file.filename == "":
        return jsonify({"error": "未选择文件"}), 400

    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "仅支持 .csv 格式文件"}), 400

    # 保存上传文件
    upload_dir = BASE_DIR / "data" / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex[:8]
    csv_path = upload_dir / f"upload_{file_id}.csv"
    file.save(str(csv_path))

    # 图表输出目录
    chart_dir = BASE_DIR / "static" / "img"
    chart_dir.mkdir(parents=True, exist_ok=True)

    with _project_lock:
        _clean_volatile_modules()
        _set_project_path(PROJECT1_ROOT)
        try:
            from src.data_cleaner import clean_corpus  # noqa: E402
            from src.data_analyzer import analyze_corpus  # noqa: E402
            from config import settings as p1_settings  # noqa: E402

            logger = logging.getLogger("project1")

            # Step 1: 清洗 — 将上传文件作为 chatlog 类型处理
            data_paths = {"chatlog": csv_path}
            clean_result = clean_corpus(data_paths=data_paths, logger=logger)

            # 获取清洗后的文件路径
            clean_csv_path = p1_settings.PROCESSED_DIR / "clean_chatlog.csv"
            clean_row_count = 0
            if clean_csv_path.exists():
                import pandas as pd
                try:
                    df = pd.read_csv(clean_csv_path)
                    clean_row_count = len(df)
                except Exception:
                    pass

            # Step 2: 全量统计分析（包含 FAQ/Product/Aftersales/Chatlog 四类）
            output_plot = chart_dir / f"corpus_distribution_{file_id}.png"
            stats = {}
            try:
                stats = analyze_corpus(
                    output_plot_path=output_plot,
                    show_plot=False,
                    logger=logger,
                )
            except ValueError:
                stats = {"chatlog": {"已上传数据": clean_row_count}}

            # Step 3: 收集所有图表到 static/img
            chart_files = []
            p1_output = p1_settings.OUTPUT_DIR
            if p1_output.exists():
                for f in p1_output.glob("*.png"):
                    dest = chart_dir / f.name
                    shutil.copy2(f, dest)
                    chart_files.append(f.name)

            if output_plot.exists() and output_plot.name not in chart_files:
                chart_files.append(output_plot.name)

        except Exception as e:
            current_app.logger.error(f"Project1 error: {traceback.format_exc()}")
            return jsonify({"error": f"数据处理失败: {str(e)}"}), 500
        finally:
            _clean_volatile_modules()
            _set_project_path(PROJECT3_ROOT)
            import config as _p3c  # noqa: F401, F811
            import utils as _p3u    # noqa: F401, F811

    return jsonify({
        "stats": stats,
        "charts": chart_files,
        "clean_row_count": clean_row_count,
        "file_id": file_id,
        "message": "数据处理完成",
    })


@app.route("/api/project1/health", methods=["GET"])
def project1_health():
    """Project1 可用性检查"""
    project1_available = PROJECT1_ROOT.exists()
    return jsonify({
        "available": project1_available,
        "path": str(PROJECT1_ROOT),
    })


# ═══════════════════════════════════════════════════════════════════
# 静态文件服务 — 图表图片
# ═══════════════════════════════════════════════════════════════════

@app.route("/charts/<path:filename>")
def serve_chart(filename):
    """从 Project1 输出目录提供图表文件"""
    chart_dir = PROJECT1_ROOT / "data" / "output"
    if (chart_dir / filename).exists():
        return send_from_directory(str(chart_dir), filename)
    local_dir = BASE_DIR / "static" / "img"
    return send_from_directory(str(local_dir), filename)


# ═══════════════════════════════════════════════════════════════════
# 全局错误处理
# ═══════════════════════════════════════════════════════════════════

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


# ═══════════════════════════════════════════════════════════════════
# 启动入口
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════════╗
║   AIoT 电商智能客服 — 作品集展示平台                              ║
║                                                                  ║
║   对标: 京东京小智 · 抖音飞鸽                                     ║
║   技术链路: 数据清洗 → 意图识别 → RAG对话                         ║
║                                                                  ║
║   访问: http://localhost:5000                                     ║
╚══════════════════════════════════════════════════════════════════╝
    """)
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_ENV") != "production",
    )
