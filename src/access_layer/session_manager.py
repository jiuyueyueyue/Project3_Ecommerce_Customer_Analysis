"""
session_manager.py
==================
会话生命周期管理 —— 对标飞鸽平台会话模块。

功能：
    1. 创建 / 查询 / 销毁会话
    2. 会话超时自动回收
    3. 会话元数据（用户ID、来源渠道、开始时间）维护

使用方式：
    from src.access_layer.session_manager import SessionManager
    mgr = SessionManager()
    session_id = mgr.create_session(user_id="U123", channel="web")
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import uuid4

from config.settings import SESSION_TIMEOUT_SECONDS
from utils.logger import get_logger

logger = get_logger(__name__)


class Session:
    """单个会话对象。

    Attributes:
        session_id:  会话唯一标识
        user_id:     用户ID
        channel:     来源渠道（web / app / wechat）
        created_at:  创建时间
        last_active: 最后活跃时间
        metadata:    扩展元数据
    """

    def __init__(
        self,
        user_id: str,
        channel: str = "web",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.session_id: str = str(uuid4())[:8]
        self.user_id: str = user_id
        self.channel: str = channel
        self.created_at: datetime = datetime.now()
        self.last_active: datetime = datetime.now()
        self.metadata: Dict[str, Any] = metadata or {}

    def touch(self) -> None:
        """更新最后活跃时间。"""
        self.last_active = datetime.now()

    def is_expired(self, timeout: int = SESSION_TIMEOUT_SECONDS) -> bool:
        """检查会话是否超时。

        Args:
            timeout: 超时秒数

        Returns:
            bool: True=已超时
        """
        elapsed = (datetime.now() - self.last_active).total_seconds()
        return elapsed > timeout

    def to_dict(self) -> Dict[str, Any]:
        """导出会话信息为字典。"""
        return {
            "session_id": self.session_id,
            "user_id": self.user_id,
            "channel": self.channel,
            "created_at": self.created_at.isoformat(),
            "last_active": self.last_active.isoformat(),
            "metadata": self.metadata,
        }


class SessionManager:
    """会话管理器 —— 内存存储，后续可替换为 Redis。

    生产环境优化方向：
        - Redis 存储替代内存字典
        - 会话持久化到 chat_log 目录
        - 分布式会话共享（多实例部署）
    """

    def __init__(self) -> None:
        self._sessions: Dict[str, Session] = {}
        logger.info("SessionManager 初始化完成（内存模式）")

    def create_session(
        self,
        user_id: str,
        channel: str = "web",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """创建新会话。

        Args:
            user_id:  用户标识
            channel:  来源渠道
            metadata: 扩展数据

        Returns:
            str: session_id
        """
        session = Session(user_id=user_id, channel=channel, metadata=metadata)
        self._sessions[session.session_id] = session
        logger.info("会话创建: %s (用户=%s, 渠道=%s)", session.session_id, user_id, channel)
        return session.session_id

    def get_session(self, session_id: str) -> Optional[Session]:
        """获取会话对象。

        Args:
            session_id: 会话ID

        Returns:
            Session | None
        """
        session = self._sessions.get(session_id)
        if session and session.is_expired():
            logger.info("会话已过期，自动清理: %s", session_id)
            self.destroy_session(session_id)
            return None
        return session

    def destroy_session(self, session_id: str) -> bool:
        """销毁会话。

        Args:
            session_id: 会话ID

        Returns:
            bool: True=成功, False=不存在
        """
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("会话已销毁: %s", session_id)
            return True
        return False

    def list_active_sessions(self) -> List[Dict[str, Any]]:
        """列出所有活跃会话（自动清理过期）。

        Returns:
            List[Dict]: 活跃会话信息列表
        """
        expired = [
            sid
            for sid, s in self._sessions.items()
            if s.is_expired()
        ]
        for sid in expired:
            self.destroy_session(sid)
        return [s.to_dict() for s in self._sessions.values()]

    def touch_session(self, session_id: str) -> bool:
        """更新会话活跃时间。

        Args:
            session_id: 会话ID

        Returns:
            bool: True=成功, False=不存在
        """
        session = self._sessions.get(session_id)
        if session:
            session.touch()
            return True
        return False
