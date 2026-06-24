"""
document_loader.py
==================
业务知识文档加载与文本切片模块。

功能：
    1. 支持 Markdown / TXT / PDF 格式文档加载
    2. RecursiveCharacterTextSplitter 文本切片（保持语义连续性）
    3. 支持自定义切片大小、重叠大小
"""
from pathlib import Path
from typing import List, Optional, Union

from config.llm_config import CHUNK_SIZE, CHUNK_OVERLAP
from config.settings import DATA_KNOWLEDGE_DIR
from utils.logger import get_logger

logger = get_logger(__name__)


def load_knowledge_documents(
    knowledge_dir: Optional[Union[str, Path]] = None,
    glob_pattern: str = "**/*.md",
) -> List[str]:
    """从知识库目录加载全部业务文档，拆分为文本切片。

    加载策略：
        1. 扫描目录下匹配 glob_pattern 的所有文件
        2. 读取文本内容
        3. 通过 RecursiveCharacterTextSplitter 切片
        4. 过滤空/过短切片

    Args:
        knowledge_dir: 知识库文档目录（默认使用 config.DATA_KNOWLEDGE_DIR）
        glob_pattern: 文件匹配模式（默认 **/*.md）

    Returns:
        List[str]: 文本切片列表

    Raises:
        FileNotFoundError: 知识库目录不存在
        ValueError: 未找到匹配的文档

    Example:
        >>> docs = load_knowledge_documents()
        >>> print(f"加载了 {len(docs)} 个文本切片")
    """
    if knowledge_dir is None:
        knowledge_dir = DATA_KNOWLEDGE_DIR

    k_dir = Path(knowledge_dir)

    if not k_dir.exists():
        raise FileNotFoundError(
            f"知识库目录不存在: {k_dir.resolve()}。"
            f"请先创建目录并放入业务知识文档（.md/.txt/.pdf）。"
        )

    logger.info("扫描知识库目录: %s", k_dir)

    # 收集所有匹配文件
    doc_files = list(k_dir.glob(glob_pattern))
    if not doc_files:
        raise ValueError(
            f"未找到匹配 '{glob_pattern}' 的文档文件，"
            f"请确保知识库目录中包含文档。"
        )

    logger.info("找到 %d 个文档文件", len(doc_files))

    # 读取文件内容
    raw_texts: List[str] = []
    for file_path in doc_files:
        try:
            content = file_path.read_text(encoding="utf-8")
            if content.strip():
                raw_texts.append(content)
                logger.debug("已读取: %s (%d 字符)", file_path.name, len(content))
            else:
                logger.warning("跳过空文件: %s", file_path.name)
        except UnicodeDecodeError:
            logger.warning("编码不兼容，跳过: %s", file_path.name)
        except Exception as e:
            logger.error("读取文件失败 %s: %s", file_path.name, e)

    if not raw_texts:
        raise ValueError("所有文档均无法读取，请检查文件编码与权限。")

    logger.info("成功读取 %d 份文档", len(raw_texts))

    # 文本切片
    chunks = split_documents(raw_texts, CHUNK_SIZE, CHUNK_OVERLAP)

    logger.info(
        "文档切片完成: %d 个切片 (chunk_size=%d, overlap=%d)",
        len(chunks),
        CHUNK_SIZE,
        CHUNK_OVERLAP,
    )

    return chunks


def split_documents(
    texts: List[str],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
    separators: Optional[List[str]] = None,
) -> List[str]:
    """对文档列表进行文本切片。

    使用 LangChain 的 RecursiveCharacterTextSplitter 按自然边界
    （段落→句子→字符）递归分割，保持语义连续性。

    Args:
        texts: 原始文档文本列表
        chunk_size: 切片大小（字符数）
        chunk_overlap: 相邻切片重叠字符数
        separators: 分割符优先级列表（None=使用默认 ["\\n\\n", "\\n", "。", ".", " ", ""]）

    Returns:
        List[str]: 切片后文本列表

    Note:
        如果 langchain 不可用，会退化为按 chunk_size 简单分片。
    """
    if separators is None:
        separators = ["\n\n", "\n", "。", ".", " ", ""]

    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators,
            length_function=len,
        )

        all_chunks: List[str] = []
        for text in texts:
            chunks = splitter.split_text(text)
            all_chunks.extend(chunks)

        # 过滤太短的切片
        all_chunks = [c for c in all_chunks if len(c.strip()) > 10]

        logger.debug(
            "使用 LangChain RecursiveCharacterTextSplitter 切片"
        )
        return all_chunks

    except ImportError:
        logger.warning(
            "langchain 未安装，使用简单切片模式。"
            "建议: pip install langchain 启用语义切片"
        )
        # 退化：简单按 chunk_size 切片
        all_chunks: List[str] = []
        for text in texts:
            for i in range(0, len(text), chunk_size - chunk_overlap):
                chunk = text[i: i + chunk_size].strip()
                if len(chunk) > 10:
                    all_chunks.append(chunk)
        return all_chunks


def create_business_knowledge_template() -> str:
    """生成业务知识文档模板（首次使用时的默认知识库内容）。

    Returns:
        str: 业务知识文档 Markdown 内容
    """
    return """# 跨境电商业务知识库

## 一、退换货政策
### 1.1 退货条件
- 商品保持原包装完整，未使用，不影响二次销售
- 签收后7天内可申请退货，15天内可申请换货
- 特殊商品（食品、内衣、定制商品）不支持无理由退换

### 1.2 退货流程
1. 客户在订单详情页点击"申请退货"
2. 填写退货原因并上传商品照片
3. 客服审核（1个工作日内）
4. 审核通过后客户寄回商品
5. 仓库验收入库
6. 退款到原支付账户（3-5个工作日）

### 1.3 运费政策
- 商品质量问题：卖家承担来回运费
- 客户个人原因：客户承担退货运费
- 平台优惠期间下单的订单，按活动规则执行

## 二、物流配送
### 2.1 配送时效
- 国内仓发货：1-3个工作日送达
- 海外仓发货（直邮）：7-15个工作日
- 保税仓发货：3-7个工作日

### 2.2 物流跟踪
- 发货后自动推送物流单号
- 支持在订单详情页实时查看物流轨迹
- 超过预计时效未收到可联系客服查询

### 2.3 超时赔付
- 超过承诺时效48小时未送达，赔偿订单金额的5%（最高50元）
- 超过承诺时效72小时未送达，赔偿订单金额的10%（最高100元）

## 三、订单管理
### 3.1 订单状态说明
- 待付款：已下单未支付，30分钟后自动取消
- 待发货：已付款，仓库备货中
- 已发货：商品已出库，物流运输中
- 已完成：客户已确认收货
- 已取消：订单已取消（超时未付/客户主动取消）

### 3.2 修改订单
- 未发货时可修改收货地址
- 未发货时可取消订单，全额退款
- 已发货后不可修改订单信息

## 四、常见问题 (FAQ)
### 4.1 支付方式
支持：支付宝、微信支付、银联卡、信用卡（Visa/MasterCard）、PayPal

### 4.2 发票开具
- 支持开具电子发票和纸质发票
- 电子发票在确认收货后自动发送至注册邮箱
- 纸质发票随包裹寄送（需在下单时勾选）

### 4.3 客服联系
- 在线客服：工作日 9:00-18:00（实时响应）
- 邮件客服：support@example.com（24小时内回复）
- 紧急电话：400-XXX-XXXX
"""
