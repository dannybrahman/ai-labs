"""The ReAct agent (Listings 4.15-4.28): think (LLM call) -> act (run tools) -> repeat.

run()  loops step() until a final response or max_steps.
step() rebuilds the LLM request from *all* events, so the model sees the full history each time.
Structured output works by adding a `final_answer` tool and forcing tool use (tool_choice="required").

Ch05 adds tool callbacks (Listings 5.24-5.25): before_tool_callbacks can replace a tool call
(e.g. a human denies it), after_tool_callbacks can replace a tool result (e.g. compress it).
See agent/callbacks.py.

Ch05 snapshot of the book's agent, plus one change from the book's final version:
plain functions passed as tools are wrapped in FunctionTool (Listing 4.1 relies on this).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, List, Optional, Type

from pydantic import BaseModel

from agent.context import AgentResult, ExecutionContext
from agent.llm import LlmClient, LlmRequest, LlmResponse
from agent.tools.base import BaseTool, FunctionTool
from agent.tools.helpers import format_tool_definition
from agent.types import Event, Message, ToolCall, ToolResult

logger = logging.getLogger(__name__)


class Agent:
    """Tool-calling agent with a ReAct loop."""

    def __init__(
        self,
        model: LlmClient,
        tools: List[BaseTool] | None = None,
        instructions: str = "",
        max_steps: int = 10,
        name: str = "agent",
        description: str = "",
        output_type: Optional[Type[BaseModel]] = None,
        before_tool_callbacks: list[Callable] | None = None,
        after_tool_callbacks: list[Callable] | None = None,
    ):
        self.model = model
        self.before_tool_callbacks = before_tool_callbacks or []
        self.after_tool_callbacks = after_tool_callbacks or []
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.description = description
        self.output_type = output_type
        self.output_tool_name: str | None = None
        self.tools = self._setup_tools(tools or [])

    # ------------------------------------------------------------------ core loop

    async def run(self, user_input: str | None = None, context: ExecutionContext | None = None, verbose: bool = False) -> AgentResult:
        """Execute the agent until it produces a final result or hits max_steps."""
        if context is None:
            context = ExecutionContext()

        if user_input:
            context.add_event(Event(
                execution_id=context.execution_id,
                author="user",
                content=[Message(role="user", content=user_input)],
            ))

        while not context.final_result and context.current_step < self.max_steps:
            await self.step(context, verbose=verbose)

            if context.events:
                last_event = context.events[-1]
                if self._is_final_response(last_event):
                    context.final_result = self._extract_final_result(last_event)

        return AgentResult(output=context.final_result, context=context)

    async def step(self, context: ExecutionContext, verbose: bool = False) -> None:
        """One think-act cycle: ask the LLM, record its response, run any tools it requested."""
        llm_request = self._prepare_llm_request(context)
        llm_response = await self.think(llm_request)

        if verbose:
            self._log_response(llm_response)

        context.add_event(Event(execution_id=context.execution_id, author=self.name, content=llm_response.content))

        tool_calls = [c for c in llm_response.content if isinstance(c, ToolCall)]
        if tool_calls:
            await self.act(context, tool_calls)

        context.increment_step()

    async def think(self, llm_request: LlmRequest) -> LlmResponse:
        """Call the LLM to decide the next action."""
        return await self.model.generate(llm_request)

    async def act(self, context: ExecutionContext, tool_calls: List[ToolCall]) -> None:
        """Run each requested tool. Unknown tools and exceptions become error ToolResults,
        so the LLM sees what went wrong instead of the run crashing.

        Per call: before-callbacks (first non-None value replaces the tool run) -> tool ->
        after-callbacks (each non-None ToolResult replaces the current one, in order).
        Callbacks may be sync or async. An exception inside a callback is not caught.
        """
        tools_dict = {t.name: t for t in self.tools}
        results = []

        for tool_call in tool_calls:
            if tool_call.name not in tools_dict:
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="error",
                    content=[f"Tool '{tool_call.name}' not found"],
                ))
                continue

            # before_tool callbacks: a non-None return short-circuits the tool
            skip = False
            for cb in self.before_tool_callbacks:
                cb_result = cb(context, tool_call)
                if hasattr(cb_result, "__await__"):
                    cb_result = await cb_result
                if cb_result is not None:
                    results.append(ToolResult(
                        tool_call_id=tool_call.tool_call_id,
                        name=tool_call.name,
                        status="success",
                        content=[cb_result],
                    ))
                    skip = True
                    break
            if skip:
                continue

            tool_obj = tools_dict[tool_call.name]
            try:
                output = await tool_obj(context, **tool_call.arguments)
                tool_result = ToolResult(
                    tool_call_id=tool_call.tool_call_id, name=tool_call.name, status="success", content=[output],
                )
            except Exception as e:
                tool_result = ToolResult(
                    tool_call_id=tool_call.tool_call_id, name=tool_call.name, status="error", content=[str(e)],
                )

            # after_tool callbacks: each non-None return replaces the result (they chain)
            for cb in self.after_tool_callbacks:
                cb_result = cb(context, tool_result)
                if hasattr(cb_result, "__await__"):
                    cb_result = await cb_result
                if cb_result is not None:
                    tool_result = cb_result

            results.append(tool_result)

        if results:
            context.add_event(Event(execution_id=context.execution_id, author=self.name, content=results))

    # ------------------------------------------------------------------ internals

    def _prepare_llm_request(self, context: ExecutionContext) -> LlmRequest:
        """Flatten every event into one content list (Listings 4.21, 4.26)."""
        flat_contents = []
        for event in context.events:
            flat_contents.extend(event.content)

        instructions = [self.instructions] if self.instructions else []

        if self.output_tool_name:
            tool_choice = "required"  # structured output: the model must finish via final_answer
        elif self.tools:
            tool_choice = "auto"
        else:
            tool_choice = None

        return LlmRequest(instructions=instructions, contents=flat_contents, tools=self.tools, tool_choice=tool_choice)

    def _is_final_response(self, event: Event) -> bool:
        """Free text: an event with no tool activity. Structured: a successful final_answer result."""
        if self.output_tool_name:
            return any(
                isinstance(item, ToolResult) and item.name == self.output_tool_name and item.status == "success"
                for item in event.content
            )
        has_tool_calls = any(isinstance(c, ToolCall) for c in event.content)
        has_tool_results = any(isinstance(c, ToolResult) for c in event.content)
        return not has_tool_calls and not has_tool_results

    def _extract_final_result(self, event: Event) -> Any:
        if self.output_tool_name:
            for item in event.content:
                if (
                    isinstance(item, ToolResult)
                    and item.name == self.output_tool_name
                    and item.status == "success"
                    and item.content
                ):
                    return item.content[0]

        for item in event.content:
            if isinstance(item, Message) and item.role == "assistant":
                return item.content
        return None

    def _setup_tools(self, tools: List) -> List[BaseTool]:
        """Wrap plain functions, then add the `final_answer` tool if output_type is set (Listing 4.25)."""
        tools = [t if isinstance(t, BaseTool) else FunctionTool(t) for t in tools]

        if self.output_type is not None:
            output_schema = self.output_type.model_json_schema()
            output_schema.pop("title", None)
            output_schema.pop("$defs", None)

            tool_definition = format_tool_definition(
                "final_answer",
                "Return the final structured answer matching the required schema.",
                {"type": "object", "properties": {"output": output_schema}, "required": ["output"]},
            )

            captured_type = self.output_type

            def _parse_output(output) -> str:
                # Validation errors raise -> become an error ToolResult -> the LLM gets to retry.
                if isinstance(output, dict):
                    return captured_type.model_validate(output)
                return output

            tools.append(FunctionTool(
                func=_parse_output,
                name="final_answer",
                description="Return the final structured answer matching the required schema.",
                tool_definition=tool_definition,
            ))
            self.output_tool_name = "final_answer"

        return tools

    def _log_response(self, response: LlmResponse):
        for item in response.content:
            if isinstance(item, Message):
                logger.info(f"[{self.name}] {item.content}")
            elif isinstance(item, ToolCall):
                logger.info(f"[{self.name}] Tool call: {item.name}({item.arguments})")
        if response.error_message:
            logger.warning(f"[{self.name}] LLM error: {response.error_message}")
