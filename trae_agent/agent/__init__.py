# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Agent module for Trae Agent."""

__all__ = ["BaseAgent", "TraeAgent", "Agent"]


def __getattr__(name: str):
    if name == "Agent":
        from trae_agent.agent.agent import Agent

        return Agent
    if name == "BaseAgent":
        from trae_agent.agent.base_agent import BaseAgent

        return BaseAgent
    if name == "TraeAgent":
        from trae_agent.agent.trae_agent import TraeAgent

        return TraeAgent
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
