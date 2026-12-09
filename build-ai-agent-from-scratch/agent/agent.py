"""The ReAct agent (Listings 4.15-4.28, 5.24-5.25, 6.12-6.13, 6.20-6.23, 6.35, 6.38).

run()  loops step() until a final response or max_steps.
step() rebuilds the LLM request from *all* events, so the model sees the full history each time.
Structured output works by adding a `final_answer` tool and forcing tool use (tool_choice="required").

Ch05 adds tool callbacks: before_tool_callbacks can replace a tool call (e.g. a human denies it),
after_tool_callbacks can replace a tool result (e.g. compress it). See agent/callbacks.py.

Ch06 adds:
  - sessions: run(session_id=...) restores earlier events and state, and saves them afterwards
  - before_llm_callbacks(context, request): edit the request (context optimization), or return
    an LlmResponse to skip the LLM call entirely
  - pause and resume: tools with requires_confirmation stop the run with
    status="pending_confirmation"; run(session_id=..., tool_confirmations=[...]) continues it
  - long-term memory: with a memory_manager, a MemoryTool injects past experiences before each
    LLM call, and each finished run is saved as a new memory

Based on the book's final agent with the ch07+ features left out, plus these changes:
  - plain functions passed as tools are wrapped in FunctionTool (Listing 4.1 relies on this)
  - confirmations follow Listings 6.21-6.23: modified_arguments are merged over the original
    arguments, the user's rejection reason reaches the LLM, and every pending call gets a result
    (an approved tool that no longer exists, or a new message sent instead of a decision, would
    otherwise leave a tool call unanswered, which the API rejects)
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Type

from pydantic import BaseModel

from agent.context import AgentResult, ExecutionContext, PendingToolCall, ToolConfirmation
from agent.llm import LlmClient, LlmRequest, LlmResponse
from agent.tools.base import BaseTool, FunctionTool
from agent.tools.helpers import format_tool_definition
from agent.types import Event, Message, ToolCall, ToolResult

if TYPE_CHECKING:
    from agent.memory.long_term import TaskMemoryManager
    from agent.memory.session import BaseSessionManager

logger = logging.getLogger(__name__)


class Agent:
    """Tool-calling agent with a ReAct loop, callbacks, sessions, and memory."""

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
        session_manager: Optional["BaseSessionManager"] = None,
        memory_manager: Optional["TaskMemoryManager"] = None,
        before_llm_callbacks: list[Callable] | None = None,
    ):
        self.model = model
        self.instructions = instructions
        self.max_steps = max_steps
        self.name = name
        self.description = description
        self.output_type = output_type
        self.output_tool_name: str | None = None
        self.before_tool_callbacks = before_tool_callbacks or []
        self.after_tool_callbacks = after_tool_callbacks or []
        self.before_llm_callbacks = before_llm_callbacks or []
        self.session_manager = session_manager
        self.memory_manager = memory_manager
        self.tools = self._setup_tools(tools or [])

    # ------------------------------------------------------------------ core loop

    async def run(
        self,
        user_input: str | None = None,
        context: ExecutionContext | None = None,
        session_id: str | None = None,
        tool_confirmations: list[ToolConfirmation] | None = None,
        verbose: bool = False,
    ) -> AgentResult:
        """Execute the agent until it produces a final result, pauses for confirmation, or hits max_steps."""
        session = None
        if session_id and self.session_manager:
            session = await self.session_manager.get_or_create(session_id)

        if context is None:
            context = ExecutionContext(
                session=session,
                session_manager=self.session_manager,
                memory_manager=self.memory_manager,
            )
            if session:  # restore the conversation so far
                context.events = list(session.events)
                context.state = dict(session.state)
        elif context.memory_manager is None:
            context.memory_manager = self.memory_manager

        # Resume after a pause. A new message without decisions counts as "not approved".
        if tool_confirmations is not None or (user_input and context.state.get("pending_tool_calls")):
            await self._process_confirmations(context, tool_confirmations or [])

        if user_input:
            context.add_event(Event(
                execution_id=context.execution_id,
                author="user",
                content=[Message(role="user", content=user_input)],
            ))

        while not context.final_result and context.current_step < self.max_steps:
            result = await self.step(context, verbose=verbose)

            if result and result.status == "pending_confirmation":
                await self._save_session(session, context)
                return result

            if context.events:
                last_event = context.events[-1]
                if self._is_final_response(last_event):
                    context.final_result = self._extract_final_result(last_event)

        if self.memory_manager:
            try:
                await self.memory_manager.save(context)
            except Exception as e:  # memory is best-effort; never fail the run over it
                logger.warning(f"Failed to save memory: {e}")

        await self._save_session(session, context)
        return AgentResult(output=context.final_result, context=context)

    async def step(self, context: ExecutionContext, verbose: bool = False) -> AgentResult | None:
        """One think-act cycle: ask the LLM, record its response, run any tools it requested.
        Returns an AgentResult only when the run must pause for confirmation."""
        llm_request = await self._prepare_llm_request(context)

        # before_llm callbacks may edit llm_request in place, or return an LlmResponse to skip the LLM
        llm_response = None
        for callback in self.before_llm_callbacks:
            cb_result = callback(context, llm_request)
            if hasattr(cb_result, "__await__"):
                cb_result = await cb_result
            if isinstance(cb_result, LlmResponse):
                llm_response = cb_result
                break
        if llm_response is None:
            llm_response = await self.think(llm_request)

        if verbose:
            self._log_response(llm_response)

        context.add_event(Event(execution_id=context.execution_id, author=self.name, content=llm_response.content))

        tool_calls = [c for c in llm_response.content if isinstance(c, ToolCall)]
        if tool_calls:
            result = await self.act(context, tool_calls)
            if result and result.status == "pending_confirmation":
                return result

        context.increment_step()
        return None

    async def think(self, llm_request: LlmRequest) -> LlmResponse:
        """Call the LLM to decide the next action."""
        return await self.model.generate(llm_request)

    async def act(self, context: ExecutionContext, tool_calls: List[ToolCall]) -> AgentResult | None:
        """Run each requested tool. Unknown tools and exceptions become error ToolResults,
        so the LLM sees what went wrong instead of the run crashing.

        Per call: confirmation check (pause instead of running) -> before-callbacks (first non-None
        value replaces the tool run) -> tool -> after-callbacks (each non-None ToolResult replaces
        the current one, in order). Callbacks may be sync or async; their exceptions are not caught.
        """
        tools_dict = {t.name: t for t in self.tools}
        results = []
        pending = []

        for tool_call in tool_calls:
            if tool_call.name not in tools_dict:
                results.append(ToolResult(
                    tool_call_id=tool_call.tool_call_id,
                    name=tool_call.name,
                    status="error",
                    content=[f"Tool '{tool_call.name}' not found"],
                ))
                continue

            tool_obj = tools_dict[tool_call.name]

            if tool_obj.requires_confirmation:
                pending.append(PendingToolCall(
                    tool_call=tool_call,
                    confirmation_message=tool_obj.get_confirmation_message(tool_call.arguments),
                ))
                continue  # not executed, no ToolResult yet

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

            try:
                output = await tool_obj(context, **tool_call.arguments)
                tool_result = ToolResult(
                    tool_call_id=tool_call.tool_call_id, name=tool_call.name, status="success", content=[output],
                )
            except Exception as e:
                tool_result = ToolResult(
                    tool_call_id=tool_call.tool_call_id, name=tool_call.name, status="error", content=[str(e)],
                )

            for cb in self.after_tool_callbacks:
                cb_result = cb(context, tool_result)
                if hasattr(cb_result, "__await__"):
                    cb_result = await cb_result
                if cb_result is not None:
                    tool_result = cb_result

            results.append(tool_result)

        if results:
            context.add_event(Event(execution_id=context.execution_id, author=self.name, content=results))

        if pending:
            # Stored as plain dicts so the session (and its state) stays serializable
            context.state["pending_tool_calls"] = [p.model_dump() for p in pending]
            return AgentResult(output=None, context=context, status="pending_confirmation", pending_tool_calls=pending)
        return None

    # ------------------------------------------------------------------ internals

    async def _prepare_llm_request(self, context: ExecutionContext) -> LlmRequest:
        """Flatten every event into one content list, then let tools edit the request (Listings 4.21, 4.26, 6.38).
        Tools without a tool_definition (like MemoryTool) are hidden from the LLM."""
        flat_contents = []
        for event in context.events:
            flat_contents.extend(event.content)

        instructions = [self.instructions] if self.instructions else []
        llm_tools = [t for t in self.tools if t.tool_definition is not None]

        if self.output_tool_name:
            tool_choice = "required"  # structured output: the model must finish via final_answer
        elif llm_tools:
            tool_choice = "auto"
        else:
            tool_choice = None

        request = LlmRequest(
            model_id=getattr(self.model, "model", None),
            instructions=instructions,
            contents=flat_contents,
            tools=llm_tools,
            tool_choice=tool_choice,
        )
        for tool_obj in self.tools:
            await tool_obj.process_llm_request(context, request)
        return request

    async def _process_confirmations(self, context: ExecutionContext, confirmations: list[ToolConfirmation]) -> None:
        """Give every pending tool call a ToolResult: run the approved ones, report the rest as rejected."""
        pending = [PendingToolCall.model_validate(d) for d in context.state.pop("pending_tool_calls", [])]
        if not pending:
            return

        tools_dict = {t.name: t for t in self.tools}
        by_id = {c.tool_call_id: c for c in confirmations}
        results = []

        for pending_call in pending:
            tc = pending_call.tool_call
            confirmation = by_id.get(tc.tool_call_id)
            tool_obj = tools_dict.get(tc.name)

            if confirmation and confirmation.approved and tool_obj:
                args = {**tc.arguments, **(confirmation.modified_arguments or {})}
                try:
                    output = await tool_obj(context, **args)
                    results.append(ToolResult(tool_call_id=tc.tool_call_id, name=tc.name, status="success", content=[output]))
                except Exception as e:
                    results.append(ToolResult(tool_call_id=tc.tool_call_id, name=tc.name, status="error", content=[str(e)]))
            else:
                if confirmation and confirmation.approved:
                    reason = f"Tool '{tc.name}' not found"
                elif confirmation:
                    reason = confirmation.reason or "Tool execution was rejected by user."
                else:
                    reason = "Tool execution was not approved."
                results.append(ToolResult(tool_call_id=tc.tool_call_id, name=tc.name, status="error", content=[reason]))

        context.add_event(Event(execution_id=context.execution_id, author=self.name, content=results))

    async def _save_session(self, session, context: ExecutionContext) -> None:
        if session and self.session_manager:
            session.events = list(context.events)
            session.state = dict(context.state)
            await self.session_manager.save(session)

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
        """Wrap plain functions, add `final_answer` if output_type is set (Listing 4.25),
        and add the MemoryTool if there is a memory_manager (Listing 6.35)."""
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

        if self.memory_manager:
            from agent.tools.memory_tool import MemoryTool
            tools.append(MemoryTool())

        return tools

    def _log_response(self, response: LlmResponse):
        for item in response.content:
            if isinstance(item, Message):
                logger.info(f"[{self.name}] {item.content}")
            elif isinstance(item, ToolCall):
                logger.info(f"[{self.name}] Tool call: {item.name}({item.arguments})")
        if response.error_message:
            logger.warning(f"[{self.name}] LLM error: {response.error_message}")
