"""Agent 工厂：默认使用 pydantic-ai 后端，失败时回退到旧的 ReAct 实现。"""

from __future__ import annotations

import logging

from src.config import AGENT_BACKEND

logger = logging.getLogger(__name__)


def create_agent(
    db,
    llm,
    linker,
    fewshot,
    clarifier,
    thinking_callback=None,
    **kwargs,
):
    """按配置创建 Agent。

    AGENT_BACKEND=pydantic（默认）→ pydantic-ai 版
    AGENT_BACKEND=legacy           → 旧的 agent.py
    """
    backend = (AGENT_BACKEND or "pydantic").strip().lower()
    if backend in ("pydantic", "pydantic-ai", "pydantic_ai"):
        try:
            from src.agent_pydantic import PydanticAgent

            return PydanticAgent(
                db,
                llm,
                linker,
                fewshot,
                clarifier,
                thinking_callback=thinking_callback,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001 - 依赖缺失时保证程序可用
            logger.warning("pydantic-ai 后端初始化失败，回退到 legacy：%s", exc)

    from src.agent import Agent

    legacy_keys = ("max_history_turns", "thread_store", "thread_id", "database_name")
    legacy_kwargs = {k: v for k, v in kwargs.items() if k in legacy_keys}
    return Agent(
        db,
        llm,
        linker,
        fewshot,
        clarifier,
        thinking_callback=thinking_callback,
        **legacy_kwargs,
    )
