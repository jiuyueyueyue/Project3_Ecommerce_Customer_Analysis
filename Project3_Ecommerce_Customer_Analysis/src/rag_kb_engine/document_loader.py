"""
document_loader.py
==================
知识文档加载与文本切片模块 —— 支持原始文档和 Project1 结构化输入。

功能：
    1. Markdown / TXT / PDF 文档自动加载 + 编码检测
    2. 结构化文档输入: List[Dict] → 切片（对接 Project1 预处理输出）
    3. RecursiveCharacterTextSplitter 语义切片 + 元数据保留
    4. 切片统计信息输出（数量/平均长度/来源分布）

使用方式：
    from src.rag_kb_engine.document_loader import DocumentLoader
    loader = DocumentLoader()
    chunks, metas = loader.load_and_split()                    # 从数据目录加载
    chunks, metas = loader.load_structured(project1_output)    # 从 Project1 输入
"""
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from config.llm_config import CHUNK_SIZE, CHUNK_OVERLAP, CHROMA_COLLECTION_NAME
from config.settings import DATA_RAW_KB_DIR
from utils.logger import get_logger

logger = get_logger(__name__)

# 支持的文件类型
_SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf", ".csv", ".json"}


class DocumentLoader:
    """知识文档加载器 —— 统一原始文档和结构化输入的加载切片流程。

    Attributes:
        chunk_size:    切片字符数
        chunk_overlap: 相邻切片重叠字符数
    """

    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE,
        chunk_overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        logger.info(
            "DocumentLoader 初始化: chunk=%d, overlap=%d",
            chunk_size, chunk_overlap,
        )

    # ========================================================================
    # 模式 1：从文件目录加载（原始 Markdown/TXT 文档）
    # ========================================================================
    def load_from_directory(
        self,
        knowledge_dir: Optional[Union[str, Path]] = None,
        glob_pattern: str = "**/*.md",
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """从知识库目录加载全部文档并切片。

        流程：扫描文件 → 读取文本 → 提取元数据 → 切片

        Args:
            knowledge_dir: 知识库目录（默认 data/raw_kb/）
            glob_pattern:  文件匹配模式（默认 **/*.md）

        Returns:
            Tuple[List[str], List[Dict]]:
                - chunks:   文本切片列表
                - metadatas: 元数据列表 [{"source": str, "title": str, "chunk_index": int}, ...]

        Raises:
            FileNotFoundError: 目录不存在
            ValueError:        未找到有效文档
        """
        t_start = time.perf_counter()

        if knowledge_dir is None:
            knowledge_dir = DATA_RAW_KB_DIR
        k_dir = Path(knowledge_dir)

        if not k_dir.exists():
            raise FileNotFoundError(f"知识库目录不存在: {k_dir.resolve()}")

        logger.info("扫描知识库目录: %s", k_dir)
        doc_files = sorted(k_dir.glob(glob_pattern))

        if not doc_files:
            raise ValueError(
                f"未找到匹配 '{glob_pattern}' 的文档。"
                f"请确认 {k_dir} 包含知识文档（.md/.txt）。"
            )

        # 读文件 → (文本, 元数据)
        documents: List[Tuple[str, Dict[str, Any]]] = []
        for fp in doc_files:
            text = self._read_file(fp)
            if text:
                meta = {
                    "source": fp.name,
                    "title": fp.stem,
                    "file_path": str(fp.resolve()),
                    "loaded_at": datetime.now().isoformat(),
                }
                documents.append((text, meta))
                logger.debug("已读取: %s (%d 字符)", fp.name, len(text))

        if not documents:
            raise ValueError("所有文档读取失败或为空")

        logger.info("读取完成: %d 份文档", len(documents))

        # 文本切片
        chunks, metadatas = self._split_with_metadata(documents)
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        self._log_split_stats(chunks, elapsed_ms)
        return chunks, metadatas

    # ========================================================================
    # 模式 2：结构化文档输入（对接 Project1 预处理输出）
    # ========================================================================
    def load_structured(
        self,
        documents: List[Dict[str, Any]],
        text_key: str = "content",
        title_key: str = "title",
        source_key: str = "source",
        id_key: str = "id",
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """加载 Project1 预处理后的结构化文档列表。

        预期输入格式:
            [
                {
                    "id": "doc_001",
                    "title": "退货政策",
                    "content": "签收后7天内可申请退货...",
                    "source": "faq_2025_v2",
                    "category": "after_sales",
                    ...
                },
                ...
            ]

        Args:
            documents: Project1 预处理的结构化文档列表
            text_key:  文档内容字段名（默认 "content"）
            title_key: 标题字段名（默认 "title"）
            source_key: 来源字段名（默认 "source"）
            id_key:    文档ID字段名（默认 "id"）

        Returns:
            Tuple[List[str], List[Dict]]: (chunks, metadatas)

        Raises:
            ValueError: documents 为空或缺少必要字段
        """
        t_start = time.perf_counter()

        if not documents:
            raise ValueError("结构化文档列表为空")

        if not isinstance(documents, list):
            raise TypeError(f"期望 list[dict]，实际: {type(documents).__name__}")

        logger.info("加载结构化文档: %d 条记录", len(documents))

        # 字段校验（第一条样本）
        sample = documents[0]
        missing_fields = [
            f for f in [text_key, title_key]
            if f not in sample
        ]
        if missing_fields:
            raise ValueError(
                f"文档缺少必要字段: {missing_fields}。"
                f"请确认 Project1 输出包含 '{text_key}' 和 '{title_key}' 字段。"
            )

        # 文档 → (文本, 元数据)
        doc_tuples: List[Tuple[str, Dict[str, Any]]] = []
        skipped = 0
        for doc in documents:
            text = doc.get(text_key, "")
            if not text or not str(text).strip():
                skipped += 1
                continue

            meta = {
                "source": doc.get(source_key, "project1_export"),
                "title": doc.get(title_key, "untitled"),
                "doc_id": str(doc.get(id_key, "")),
                "category": doc.get("category", ""),
                "loaded_at": datetime.now().isoformat(),
            }
            # 保留 Project1 传入的其他字段（不覆盖关键字段）
            for k, v in doc.items():
                if k not in meta and k != text_key:
                    meta[k] = v

            doc_tuples.append((str(text), meta))

        if skipped:
            logger.warning("跳过 %d 条空内容文档", skipped)

        if not doc_tuples:
            raise ValueError("所有结构化文档内容为空")

        logger.info(
            "有效文档: %d/%d 条 (跳过 %d 条空内容)",
            len(doc_tuples), len(documents), skipped,
        )

        chunks, metadatas = self._split_with_metadata(doc_tuples)
        elapsed_ms = (time.perf_counter() - t_start) * 1000
        self._log_split_stats(chunks, elapsed_ms)
        return chunks, metadatas

    # ========================================================================
    # 内部：文本切片
    # ========================================================================
    def _split_with_metadata(
        self,
        documents: List[Tuple[str, Dict[str, Any]]],
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """对文档列表执行语义切片，并为每个切片复制元数据。

        Args:
            documents: [(text, metadata), ...]

        Returns:
            (chunks, metadatas): 等长列表
        """
        try:
            from langchain.text_splitter import RecursiveCharacterTextSplitter

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", "。", ". ", " ", ""],
                length_function=len,
            )
        except ImportError:
            logger.warning("langchain 未安装，使用简单切片（建议 pip install langchain）")
            return self._simple_split(documents)

        all_chunks: List[str] = []
        all_metas: List[Dict[str, Any]] = []

        for text, meta in documents:
            try:
                split_texts = splitter.split_text(text)
            except Exception as e:
                logger.error("切片异常: %s, 回退到简单切片", e)
                split_texts = self._simple_split_one(text)

            for i, chunk in enumerate(split_texts):
                chunk = chunk.strip()
                if len(chunk) < 10:  # 过滤过短片段
                    continue
                chunk_meta = {
                    **meta,
                    "chunk_index": i,
                    "chunk_count": len(split_texts),
                    "chunk_size_chars": len(chunk),
                }
                all_chunks.append(chunk)
                all_metas.append(chunk_meta)

        return all_chunks, all_metas

    def _simple_split(
        self,
        documents: List[Tuple[str, Dict[str, Any]]],
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """简单按字符数切片（LangChain 不可用时的降级方案）。"""
        chunks, metas = [], []
        for text, meta in documents:
            sub_chunks, sub_metas = self._simple_split_one_with_meta(text, meta)
            chunks.extend(sub_chunks)
            metas.extend(sub_metas)
        return chunks, metas

    def _simple_split_one(self, text: str) -> List[str]:
        """简单切片单个文本。"""
        step = self.chunk_size - self.chunk_overlap
        return [
            text[i:i + self.chunk_size].strip()
            for i in range(0, len(text), max(step, 1))
            if len(text[i:i + self.chunk_size].strip()) >= 10
        ]

    def _simple_split_one_with_meta(
        self, text: str, meta: Dict[str, Any],
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """简单切片 + 元数据。"""
        chunks, metas = [], []
        step = self.chunk_size - self.chunk_overlap
        for i in range(0, len(text), max(step, 1)):
            chunk = text[i:i + self.chunk_size].strip()
            if len(chunk) >= 10:
                chunks.append(chunk)
                metas.append({**meta, "chunk_index": i // max(step, 1)})
        return chunks, metas

    # ========================================================================
    # 内部：文件读取
    # ========================================================================
    @staticmethod
    def _read_file(file_path: Path) -> Optional[str]:
        """读取单个文件内容（自动编码检测）。"""
        for encoding in ["utf-8", "gbk", "latin1"]:
            try:
                content = file_path.read_text(encoding=encoding)
                if content.strip():
                    return content
                return None
            except (UnicodeDecodeError, UnicodeError):
                continue
        logger.warning("无法解码文件: %s", file_path.name)
        return None

    # ========================================================================
    # 统计日志
    # ========================================================================
    def _log_split_stats(self, chunks: List[str], elapsed_ms: float) -> None:
        """输出切片统计信息到日志。"""
        if not chunks:
            return
        lengths = [len(c) for c in chunks]
        source_counts: Dict[str, int] = {}
        # 简单从 chunk 本身不可得 source，此处在 _split_with_metadata 传入的元数据中才有
        # 此处仅做基本统计
        logger.info(
            "切片统计: 总数=%d | "
            "平均长度=%.0f chars | "
            "最短=%d | 最长=%d | "
            "耗时=%.0f ms",
            len(chunks),
            sum(lengths) / len(lengths),
            min(lengths),
            max(lengths),
            elapsed_ms,
        )


# ============================================================================
# 兼容旧接口
# ============================================================================
def load_knowledge_documents(
    knowledge_dir: Optional[Union[str, Path]] = None,
    glob_pattern: str = "**/*.md",
) -> List[str]:
    """加载知识库文档并返回切片列表（兼容旧版本调用）。

    Args:
        knowledge_dir: 知识库目录
        glob_pattern:  文件匹配模式

    Returns:
        List[str]: 文本切片列表
    """
    loader = DocumentLoader()
    chunks, _ = loader.load_from_directory(knowledge_dir, glob_pattern)
    return chunks


def create_default_knowledge_files() -> List[Path]:
    """在 data/raw_kb/ 下创建默认 FAQ/售后知识文档。"""
    DATA_RAW_KB_DIR.mkdir(parents=True, exist_ok=True)

    files_content = {
        "faq.md": (
            "# 电商 FAQ 常见问题\n\n"
            "## 退换货\n"
            "Q: 如何申请退货？\n"
            "A: 签收后7天内在订单详情页点击「申请退货」，填写原因并上传商品照片。"
            "客服审核通过后寄回商品，仓库验收后3-5个工作日退款。\n\n"
            "Q: 退货运费谁承担？\n"
            "A: 商品质量问题由卖家承担来回运费，个人原因由客户承担退货运费。\n\n"
            "## 物流配送\n"
            "Q: 多久能收到货？\n"
            "A: 国内仓发货1-3个工作日，保税仓3-7个工作日，海外直邮7-15个工作日。\n\n"
            "Q: 如何查询物流进度？\n"
            "A: 在订单详情页查看实时物流轨迹，超过预计时效可联系客服查询。\n\n"
            "## 支付与发票\n"
            "Q: 支持哪些支付方式？\n"
            "A: 支付宝、微信支付、银联卡、信用卡（Visa/MasterCard）、PayPal。\n\n"
            "Q: 如何开具发票？\n"
            "A: 电子发票确认收货后自动发送至注册邮箱，纸质发票随包裹寄送（需下单时勾选）。\n\n"
            "## 客服联系\n"
            "Q: 如何联系客服？\n"
            "A: 在线客服工作日9:00-18:00，邮件 support@example.com（24小时内回复），"
            "紧急电话 400-XXX-XXXX。\n"
        ),
        "after_sales.md": (
            "# 售后规则与流程\n\n"
            "## 退货条件\n"
            "- 商品保持原包装完整，未使用，不影响二次销售\n"
            "- 签收后7天内可申请退货，15天内可申请换货\n"
            "- 特殊商品（食品、内衣、定制商品）不支持无理由退换\n\n"
            "## 退款时效\n"
            "- 仓库验收后3-5个工作日退款到原支付账户\n"
            "- 信用卡支付退款可能延长至7-15个工作日\n\n"
            "## 售后流程\n"
            "1. 客户在订单详情页点击「申请售后」\n"
            "2. 选择售后类型（退货/换货/退款）\n"
            "3. 填写原因并上传凭证照片\n"
            "4. 客服1个工作日内审核\n"
            "5. 审核通过后按指引操作\n\n"
            "## 超时赔付\n"
            "- 超过承诺时效48小时未送达，赔偿订单金额5%（最高50元）\n"
            "- 超过承诺时效72小时未送达，赔偿订单金额10%（最高100元）\n"
        ),
    }

    created: List[Path] = []
    for filename, content in files_content.items():
        file_path = DATA_RAW_KB_DIR / filename
        if not file_path.exists():
            file_path.write_text(content, encoding="utf-8")
            logger.info("知识文档已创建: %s", filename)
            created.append(file_path)

    return created
