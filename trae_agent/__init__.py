# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Trae Agent - LLM-based agent for general purpose software engineering tasks."""

__version__ = "0.1.0"

__all__ = ["BaseAgent", "TraeAgent", "LLMClient", "Tool", "ToolExecutor"]


def __getattr__(name: str):
    if name == "BaseAgent":
        from trae_agent.agent.base_agent import BaseAgent

        return BaseAgent
    if name == "TraeAgent":
        from trae_agent.agent.trae_agent import TraeAgent

        return TraeAgent
    if name == "LLMClient":
        from trae_agent.utils.llm_clients.llm_client import LLMClient

        return LLMClient
    if name == "Tool":
        from trae_agent.tools.base import Tool

        return Tool
    if name == "ToolExecutor":
        from trae_agent.tools.base import ToolExecutor

        return ToolExecutor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
