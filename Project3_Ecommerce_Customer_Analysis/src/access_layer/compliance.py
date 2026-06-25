"""
compliance.py
=============
内容安全合规校验 —— 输入敏感词拦截 + 输出合规审查。

功能：
    1. 用户输入敏感词检测（政治/诈骗/违规营销）
    2. 输出禁用词过滤（虚假承诺/绝对化用语/夸大宣传）
    3. 合规校验结果分级（PASS / WARN / BLOCK）

安全设计：
    - 敏感词命中 → BLOCK：拒绝处理，返回安全提示
    - 营销禁用词命中 → WARN：标记警告但继续返回（记录日志）
    - 无命中 → PASS：正常处理

使用方式：
    from src.access_layer.compliance import ComplianceChecker
    checker = ComplianceChecker()
    result = checker.check_input("我要退货")
    if result.passed:
        ...
"""
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional

from config.settings import (
    SENSITIVE_KEYWORDS,
    MARKETING_BANNED_WORDS,
    OUTPUT_BANNED_PROMISES,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class ComplianceVerdict(str, Enum):
    """合规判定结果。"""
    PASS = "pass"     # 通过
    WARN = "warn"     # 警告但放行
    BLOCK = "block"   # 拦截


@dataclass
class ComplianceResult:
    """合规校验结果。

    Attributes:
        passed:         是否通过（True=可继续处理）
        verdict:        判定等级
        hit_keywords:   命中的敏感词列表
        blocked_reason: 拦截原因（BLOCK 时填充）
        sanitized_text: 清洗后文本（WARN 时禁用词已替换为 ***）
    """

    passed: bool = True
    verdict: ComplianceVerdict = ComplianceVerdict.PASS
    hit_keywords: List[str] = field(default_factory=list)
    blocked_reason: str = ""
    sanitized_text: str = ""


class ComplianceChecker:
    """内容安全合规检查器。

    两层防护:
        1. 输入层: 用户消息进来时检测敏感词，命中 BLOCK 直接拒绝
        2. 输出层: AI 生成回复后校验，命中 BLOCK 替换为安全话术，
          命中 WARN 替换禁用词并记录日志

    Attributes:
        sensitive_keywords:   输入敏感词列表
        marketing_banned:     营销禁用词列表
        output_banned:        输出承诺禁用词列表
    """

    def __init__(
        self,
        custom_sensitive: Optional[List[str]] = None,
        custom_marketing_banned: Optional[List[str]] = None,
        custom_output_banned: Optional[List[str]] = None,
    ) -> None:
        """初始化合规检查器。

        Args:
            custom_sensitive:        自定义敏感词（追加到默认列表）
            custom_marketing_banned: 自定义营销禁用词
            custom_output_banned:    自定义输出禁用词
        """
        self.sensitive_keywords = list(SENSITIVE_KEYWORDS)
        self.marketing_banned = list(MARKETING_BANNED_WORDS)
        self.output_banned = list(OUTPUT_BANNED_PROMISES)

        if custom_sensitive:
            self.sensitive_keywords.extend(custom_sensitive)
        if custom_marketing_banned:
            self.marketing_banned.extend(custom_marketing_banned)
        if custom_output_banned:
            self.output_banned.extend(custom_output_banned)

        logger.info(
            "ComplianceChecker 初始化: sensitive=%d marketing=%d promises=%d",
            len(self.sensitive_keywords)
        self._compile_patterns(),
            len(self.marketing_banned),
            len(self.output_banned),
        )

    # ========================================================================
    # 输入校验
    # ========================================================================
    def check_input(self, text: str) -> ComplianceResult:
        """校验用户输入是否合规。

        检测项:
            1. 敏感词检测 → BLOCK
            2. 超长消息 → WARN (不拦截，仅记录)

        Args:
            text: 用户输入文本

        Returns:
            ComplianceResult: 校验结果
        """
        if not text or not text.strip():
            return ComplianceResult()

        # 敏感词检测
        hits = self._match_keywords(text, self.sensitive_keywords)
        if hits:
            logger.warning("输入敏感词命中: %s → %s", hits, text[:80])
            return ComplianceResult(
                passed=False,
                verdict=ComplianceVerdict.BLOCK,
                hit_keywords=hits,
                blocked_reason=(
                    f"检测到敏感内容: {', '.join(hits)}。"
                    "为保障服务安全，该消息无法处理。"
                ),
            )

        return ComplianceResult(passed=True, verdict=ComplianceVerdict.PASS)

    # ========================================================================
    # 输出校验
    # ========================================================================
    def check_output(self, text: str) -> ComplianceResult:
        """校验 AI 生成的回复是否合规。

        检测项:
            1. 绝对化用语 / 虚假承诺 → WARN (替换为 *** 并记录)
            2. 营销禁用词 → WARN (替换并记录)

        Args:
            text: AI 生成的回复文本

        Returns:
            ComplianceResult: 校验结果（含清洗后文本）
        """
        if not text:
            return ComplianceResult()

        all_banned = self.marketing_banned + self.output_banned
        hits = self._match_keywords(text, all_banned)

        if hits:
            logger.warning("输出禁用词命中: %s", hits)
            # 替换禁用词为 ***
            sanitized = text
            for word in hits:
                sanitized = sanitized.replace(word, "***")

            return ComplianceResult(
                passed=True,  # 警告但不拦截
                verdict=ComplianceVerdict.WARN,
                hit_keywords=hits,
                sanitized_text=sanitized,
            )

        return ComplianceResult(
            passed=True,
            verdict=ComplianceVerdict.PASS,
            sanitized_text=text,
        )

    # ========================================================================
    # 工具方法
    # ========================================================================
    @staticmethod
    def _match_keywords(text: str, keywords: List[str]) -> List[str]:
        """在文本中匹配关键词（大小写不敏感）。

        Args:
            text:     待检测文本
            keywords: 关键词列表

        Returns:
            List[str]: 命中的关键词
        """
        text_lower = text.lower()
        return [
            kw for kw in keywords
            if kw.lower() in text_lower
        ]

    
    def _compile_patterns(self) -> None:
        """Pre-compile regex patterns for faster matching."""
        import re
        if self.sensitive_keywords:
            self._sensitive_pattern = re.compile(
                "|".join(re.escape(kw) for kw in self.sensitive_keywords),
                re.IGNORECASE,
            )
        if self.marketing_banned:
            self._marketing_pattern = re.compile(
                "|".join(re.escape(kw) for kw in self.marketing_banned),
                re.IGNORECASE,
            )

    def _match_keywords_regex(self, text: str, pattern_key: str) -> list:
        """Faster keyword matching using compiled regex."""
        pattern = getattr(self, f"_{pattern_key}_pattern", None)
        if pattern is None:
            return []
        return list(set(pattern.findall(text)))

    def add_rate_limit(self, max_per_minute: int = 30) -> None:
        """Add simple rate limiting for compliance checks.
        
        Args:
            max_per_minute: Maximum checks per minute before warning
        """
        import time
        if not hasattr(self, "_check_timestamps"):
            self._check_timestamps = []
        now = time.time()
        # Clean old timestamps (>60s)
        self._check_timestamps = [t for t in self._check_timestamps if now - t < 60]
        self._check_timestamps.append(now)
        
        if len(self._check_timestamps) > max_per_minute:
            logger.warning("Compliance check rate exceeded: %d/min", len(self._check_timestamps))


def add_sensitive_word(self, word: str) -> None:
        """动态追加敏感词。

        Args:
            word: 新敏感词
        """
        if word not in self.sensitive_keywords:
            self.sensitive_keywords.append(word)
            logger.info("新增敏感词: %s", word)

    def get_stats(self) -> Dict:
        """获取合规模块统计信息。"""
        return {
            "sensitive_count": len(self.sensitive_keywords),
            "marketing_banned_count": len(self.marketing_banned),
            "output_banned_count": len(self.output_banned),
        }
