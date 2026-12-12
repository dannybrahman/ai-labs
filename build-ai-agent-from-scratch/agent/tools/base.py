"""Tool abstraction (Listings 4.5-4.6, 6.18, 6.37-6.38): one interface for plain functions, MCP tools, and later agents.

The agent only ever sees BaseTool: a name, a tool_definition for the LLM, and an async
`execute(context, **kwargs)`. That uniformity is what lets act() treat every tool the same.

Ch06 adds two hooks:
  - requires_confirmation: act() pauses the run instead of executing (human in the loop)
  - process_llm_request(): lets a tool edit the request before every LLM call. A tool with
    tool_definition=None is never shown to the LLM, so it can work purely through this hook
    (that is how MemoryTool injects past experiences).

Ch08 adds sandbox_executable (Listings 8.15-8.16): the function's *source code* is sent to the
E2B sandbox at the start of a run, so code the model writes there can call it directly and keep
its (possibly large) output in a Python variable instead of the context. Such a function must be
self-contained: imports inside the body, no closures, no `context` parameter.
"""

from __future__ import annotations

import inspect
import textwrap
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable, Dict

from agent.context import ExecutionContext
from agent.tools.helpers import format_tool_definition, function_to_input_schema

if TYPE_CHECKING:
    from agent.llm import LlmRequest


class BaseTool(ABC):
    """Abstract base class for all tools."""

    def __init__(
        self,
        name: str = None,
        description: str = None,
        tool_definition: Dict[str, Any] = None,
        requires_confirmation: bool = False,
        confirmation_message_template: str = "",
    ):
        self.name = name or self.__class__.__name__
        self.description = description or self.__doc__ or ""
        self._tool_definition = tool_definition
        self.requires_confirmation = requires_confirmation
        self.confirmation_message_template = confirmation_message_template or (
            "The agent wants to execute '{name}' with arguments: {arguments}. Do you approve?"
        )

    @property
    def tool_definition(self) -> Dict[str, Any] | None:
        return self._tool_definition

    def get_confirmation_message(self, arguments: dict) -> str:
        """Message shown to the user for a pending call. Template fields: {name}, {arguments}."""
        return self.confirmation_message_template.format(name=self.name, arguments=arguments)

    async def process_llm_request(self, context: ExecutionContext, request: "LlmRequest") -> None:
        """Hook to modify the LlmRequest before it is sent. Default: do nothing."""
        return None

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

    def __init__(
        self,
        func: Callable,
        name: str = None,
        description: str = None,
        tool_definition: Dict[str, Any] = None,
        requires_confirmation: bool = False,
        confirmation_message_template: str = "",
        sandbox_executable: bool = False,
    ):
        self.func = func
        self.needs_context = "context" in inspect.signature(func).parameters
        self.sandbox_executable = sandbox_executable

        # The sandbox has no ExecutionContext to inject
        if sandbox_executable and self.needs_context:
            raise ValueError(
                f"Tool '{func.__name__}' cannot be sandbox_executable "
                "because it requires 'context' parameter."
            )

        super().__init__(
            name=name or func.__name__,
            # Without the fallback, a docstring-less function would get BaseTool's `self.__doc__`,
            # i.e. FunctionTool's own class docstring, as its description (a book bug).
            description=description or (func.__doc__ or "").strip() or f"Function: {name or func.__name__}",
            tool_definition=tool_definition,
            requires_confirmation=requires_confirmation,
            confirmation_message_template=confirmation_message_template,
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

    def get_source_code(self) -> str:
        """The function's source without its @tool decorator, ready to exec in the sandbox (Listing 8.16).

        Change from the book: the source is dedented, so a tool defined inside another function or
        class (indented) still produces valid top-level code."""
        if not self.sandbox_executable:
            raise ValueError(f"Tool '{self.name}' is not marked as sandbox_executable")
        source = textwrap.dedent(inspect.getsource(self.func))
        lines = source.split('\n')
        filtered_lines = []
        skip_decorator = False
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('@tool'):
                skip_decorator = True
                if '(' not in stripped or ')' in stripped:  # single-line decorator
                    skip_decorator = False
                continue
            if skip_decorator:  # inside a multi-line @tool(...)
                if ')' in stripped:
                    skip_decorator = False
                continue
            filtered_lines.append(line)
        return '\n'.join(filtered_lines)


def tool(func=None, *, name=None, description=None, requires_confirmation=False, confirmation_message=None,
         sandbox_executable=False):
    """Decorator: `@tool`, or `@tool(name=..., description=..., requires_confirmation=True,
    confirmation_message="Delete {arguments[filename]}?", sandbox_executable=True)`, turns a
    function into a FunctionTool."""
    def decorator(f):
        return FunctionTool(
            func=f,
            name=name,
            description=description,
            requires_confirmation=requires_confirmation,
            confirmation_message_template=confirmation_message or "",
            sandbox_executable=sandbox_executable,
        )

    if func is not None:
        return decorator(func)
    return decorator
