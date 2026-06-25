"""
access_layer package
====================
会话接入层 —— 对标飞鸽平台会话管理 + 对话引擎。

模块:
    session_manager:  会话生命周期（创建/超时/销毁）
    context_manager:  多轮对话上下文维护
    compliance:       输入敏感词拦截 + 输出合规校验
    message_router:   消息分发管道（合规→意图→任务→回复）
    dialogue_engine:  飞鸽对话引擎核心（整合全链路调度）
"""
