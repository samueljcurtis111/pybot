"""PyBot Agent: a coding agent layer for PyBot.

An OpenAI-compatible LLM client, a set of workspace tools, and the tool-calling loop
that joins them. The rule-based chatbot in `bot/` stays untouched.
"""
from .llm import LLMClient, LLMError
from .loop import SYSTEM_PROMPT, Agent
from .tools import ToolError, Workspace, build_tools

__all__ = [
    "Agent",
    "LLMClient",
    "LLMError",
    "SYSTEM_PROMPT",
    "ToolError",
    "Workspace",
    "build_tools",
]
