"""Tool abstraction (Listings 4.5-4.6): one interface for plain functions, MCP tools, and later agents.

The agent only ever sees BaseTool: a name, a tool_definition for the LLM, and an async
`execute(context, **kwargs)`. That uniformity is what lets act() treat every tool the same.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict

from agent.context import ExecutionContext
from agent.tools.helpers import format_tool_definition, function_to_input_schema


class BaseTool(ABC):
    """Abstract base class for all tools."""

    def __init__(self, name: str = None, description: str = None, tool_definition: Dict[str, Any] = None):
        self.name = name or self.__class__.__name__
        self.description = description or self.__doc__ or ""
        self._tool_definition = tool_definition

    @property
    def tool_definition(self) -> Dict[str, Any] | None:
        return self._tool_definition

    @abstractmethod
    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        pass

    async def __call__(self, context: ExecutionContext, **kwargs) -> Any:
        return await self.execute(context, **kwargs)


class FunctionTool(BaseTool):
    """Wraps a sync or async Python function as a BaseTool.

    If the function declares a `context` parameter, the ExecutionContext is injected
    (and hidden from the LLM's schema), so tools can read/write run state.
    """

    def __init__(self, func: Callable, name: str = None, description: str = None, tool_definition: Dict[str, Any] = None):
        self.func = func
        self.needs_context = "context" in inspect.signature(func).parameters

        super().__init__(
            name=name or func.__name__,
            description=description or (func.__doc__ or "").strip(),
            tool_definition=tool_definition,
        )
        if self._tool_definition is None:
            self._tool_definition = self._generate_definition()

    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        if self.needs_context:
            result = self.func(context=context, **kwargs)
        else:
            result = self.func(**kwargs)
        if inspect.iscoroutine(result):  # async functions return a coroutine; await it
            return await result
        return result

    def _generate_definition(self) -> Dict[str, Any]:
        return format_tool_definition(self.name, self.description, function_to_input_schema(self.func))


def tool(func=None, *, name=None, description=None):
    """Decorator: `@tool` or `@tool(name=..., description=...)` turns a function into a FunctionTool."""
    def decorator(f):
        return FunctionTool(func=f, name=name, description=description)

    if func is not None:
        return decorator(func)
    return decorator
