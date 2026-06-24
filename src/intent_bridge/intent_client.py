"""
intent_client.py
================
意图识别客户端 —— Project2 HTTP 调用 + 本地关键词分类器降级。

双模式：
    1. remote:  HTTP 调用 Project2 → 返回 IntentResult
    2. local:   Project2 不可用时，通过关键词规则引擎分类

使用方式：
    from src.intent_bridge.intent_client import IntentClient
    client = IntentClient()
    result = client.predict("如何退换货？")  # → Intent.FAQ, confidence=0.85
"""
import re
from typing import Any, Dict, Optional

from config.settings import INTENT_CONFIDENCE_THRESHOLD
from src.intent_bridge.intent_schema import Intent, IntentResult
from utils.error_handler import api_error_handler
from utils.logger import get_logger
from utils.text_utils import normalize_text

logger = get_logger(__name__)


# ============================================================================
# 本地关键词 → 意图映射（Project2 不可用时的降级方案）
# ============================================================================
_LOCAL_KEYWORD_RULES: Dict[Intent, Dict[str, Any]] = {
    Intent.FAQ: {
        "keywords": [
            "退货", "换货", "退款", "退钱", "退换", "支付方式", "怎么付",
            "发票", "保修", "质保", "尺寸", "颜色", "材质", "规格",
            "运费", "配送", "什么时候到", "几天到", "发货", "收货",
            "政策", "规则", "流程", "如何", "怎样", "怎么办",
            "客服", "联系", "电话", "邮箱", "联系你们",
        ],
        "patterns": [
            r"(如何|怎样|怎么|如何办).*(退货|换货|退款|支付|查询)",
            r"(支持|可用).*(支付|付款|方式)",
        ],
        "confidence": 0.85,
    },
    Intent.ORDER_QUERY: {
        "keywords": [
            "订单", "下单", "买了", "购买记录", "订单号",
            "查单", "我的订单", "还没到", "多久到",
        ],
        "patterns": [r"订单.*(查询|状态|进度|在哪)"],
        "confidence": 0.80,
    },
    Intent.LOGISTICS: {
        "keywords": [
            "物流", "快递", "到哪了", "物流单号", "运单",
            "配送进度", "派送", "签收", "发货没", "发了吗",
            "没收到", "物流信息", "查快递",
        ],
        "patterns": [r"(物流|快递|配送).*(查询|进度|到哪里|多久)"],
        "confidence": 0.80,
    },
    Intent.AFTER_SALES: {
        "keywords": [
            "售后", "投诉", "坏了", "破损", "质量问题",
            "差评", "不满意", "退货申请", "换货申请",
            "退款申请", "卖家不", "商品有问题",
        ],
        "patterns": [r"(商品|产品).*(坏了|破了|烂了|有问题)"],
        "confidence": 0.78,
    },
    Intent.COMPLAINT: {
        "keywords": [
            "投诉", "举报", "欺骗", "虚假", "假货", "骗人",
            "找你们领导", "曝光", "维权", "消协", "12315",
        ],
        "patterns": [r"(我要|我要去).*(投诉|举报|曝光)"],
        "confidence": 0.82,
    },
    Intent.CHITCHAT: {
        "keywords": [
            "你好", "在吗", "谢谢", "再见", "好的",
            "嗯", "哦", "哈哈", "早安", "晚安",
        ],
        "patterns": [r"^(你好|在吗|谢谢|再见|好的|OK|ok)$"],
        "confidence": 0.90,
    },
}


class IntentClient:
    """意图识别客户端 —— 双模式（remote + local fallback）。

    调用策略:
        1. 优先调用 Project2 HTTP API（当前为骨架）
        2. Project2 不可用时降级为本地关键词规则
        3. 本地规则也未匹配 → Intent.UNKNOWN
        4. 缓存最近 N 条查询结果
    """

    def __init__(
        self,
        endpoint: Optional[str] = None,
        enable_local_fallback: bool = True,
        cache_size: int = 1000,
    ) -> None:
        """初始化意图客户端。

        Args:
            endpoint:              Project2 API 地址
            enable_local_fallback: 是否启用本地关键词降级
            cache_size:            最大缓存条目数
        """
        self.endpoint = endpoint or "http://localhost:8001/intent"
        self.enable_local = enable_local_fallback
        self._cache: Dict[str, IntentResult] = {}
        self._cache_max = cache_size
        logger.info(
            "IntentClient 初始化: endpoint=%s local_fallback=%s",
            self.endpoint, enable_local_fallback,
        )

    @api_error_handler(max_retries=2, fallback_return=IntentResult())
    def predict(
        self,
        text: str,
        context: Optional[str] = None,
        prefer_remote: bool = True,
    ) -> IntentResult:
        """意图识别主入口 —— 自动选择 remote / local 模式。

        Args:
            text:          用户消息文本
            context:       对话上下文（前一轮用户消息）
            prefer_remote: 是否优先尝试远程（默认 True）

        Returns:
            IntentResult: 意图 + 置信度 + 实体
        """
        if not text or not text.strip():
            return IntentResult(intent=Intent.CHITCHAT, confidence=0.95)

        cleaned = normalize_text(text.strip())

        # 缓存检查
        cache_key = cleaned[:100]
        if cache_key in self._cache:
            logger.debug("意图缓存命中: %s", cache_key)
            return self._cache[cache_key]

        # 尝试远程
        if prefer_remote:
            result = self._predict_remote(cleaned, context)
            if result is not None and result.intent != Intent.UNKNOWN:
                self._set_cache(cache_key, result)
                return result

        # 降级本地
        if self.enable_local:
            result = self._predict_local(cleaned)
            self._set_cache(cache_key, result)
            return result

        # 完全无法识别
        result = IntentResult(intent=Intent.UNKNOWN, confidence=0.0)
        self._set_cache(cache_key, result)
        return result

    # ========================================================================
    # 远程调用 (Project2)
    # ========================================================================
    def _predict_remote(
        self, text: str, context: Optional[str] = None,
    ) -> Optional[IntentResult]:
        """远程调用 Project2 HTTP API。

        TODO: 实际 HTTP 调用（后续迭代）
            import requests
            resp = requests.post(
                self.endpoint,
                json={"text": text, "context": context},
                timeout=3,
            )
            data = resp.json()
            return IntentResult(
                intent=Intent(data["intent"]),
                confidence=data["confidence"],
                entities=data.get("entities", {}),
                raw_response=data,
            )
        """
        # 当前返回 None，触发本地 fallback
        logger.debug("远程意图识别暂不可用，使用本地 fallback")
        return None

    # ========================================================================
    # 本地关键词分类器
    # ========================================================================
    def _predict_local(self, text: str) -> IntentResult:
        """本地关键词规则引擎分类。

        遍历 _LOCAL_KEYWORD_RULES，计算每种意图的匹配得分，
        返回得分最高的意图。

        Args:
            text: 归一化后的文本

        Returns:
            IntentResult
        """
        best_intent = Intent.UNKNOWN
        best_score = 0.0
        matched_keywords: list = []

        for intent, rules in _LOCAL_KEYWORD_RULES.items():
            score = 0.0
            kw_hits: list = []

            # 关键词匹配（每命中一个 +1 分）
            for kw in rules["keywords"]:
                if kw.lower() in text:
                    score += 1.0
                    kw_hits.append(kw)

            # 正则匹配（命中 +3 分，加权更高）
            for pattern in rules.get("patterns", []):
                if re.search(pattern, text):
                    score += 3.0
                    kw_hits.append(f"pattern:{pattern}")

            if score > best_score:
                best_score = score
                best_intent = intent
                matched_keywords = kw_hits

        # 计算置信度
        if best_score > 0:
            # 基础置信度 0.5 + 按匹配数线性增长（最高 0.95）
            base_conf = rules.get("confidence", 0.75)
            confidence = min(base_conf + best_score * 0.02, 0.95)
        else:
            confidence = 0.0

        logger.info(
            "本地意图分类: '%s' → %s (score=%.1f, conf=%.2f, keywords=%s)",
            text[:60], best_intent.value, best_score, confidence, matched_keywords[:5],
        )

        return IntentResult(
            intent=best_intent,
            confidence=round(confidence, 4),
            entities={"matched_keywords": matched_keywords},
        )

    # ========================================================================
    # 缓存管理
    # ========================================================================
    def _set_cache(self, key: str, result: IntentResult) -> None:
        """写入缓存（LRU 简单实现：超过上限时清空）。"""
        if len(self._cache) >= self._cache_max:
            self._cache.clear()
            logger.debug("意图缓存已满，自动清空")
        self._cache[key] = result

    def clear_cache(self) -> None:
        """清空意图缓存。"""
        count = len(self._cache)
        self._cache.clear()
        logger.info("意图缓存已清空 (%d 条)", count)

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计。"""
        return {
            "cache_size": len(self._cache),
            "max_size": self._cache_max,
        }
