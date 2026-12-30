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

Ch08 adds code execution (code_execution="e2b"):
  - run() starts an E2B sandbox as context.code_env, and kills it when the run ends (even on error)
  - an execute_python tool is added automatically
  - tools marked sandbox_executable have their source registered in the sandbox, and their
    definitions are listed in the system prompt, so the model's code can call them
  - skills_path: skill folders are uploaded to the sandbox, and their descriptions go in the prompt

Ch09 adds the agent tree and transfer (Listings 9.10-9.18):
  - sub_agents make a tree (each agent has at most one parent; names are unique among siblings)
  - an agent can transfer to its children, its parent and, unless disallow_transfer_to_peers,
    its siblings, through a `transfer_to_agent` tool built on the first run with each context
  - after a step that called it, run() hands the same context to the target and returns the
    target's result. current_step is NOT reset, so max_steps bounds the whole chain of transfers:
    two agents that keep transferring back and forth still stop

Based on the book's final agent with the ch10 features left out, plus these changes:
  - plain functions passed as tools are wrapped in FunctionTool (Listing 4.1 relies on this)
  - confirmations follow Listings 6.21-6.23: modified_arguments are merged over the original
    arguments, the user's rejection reason reaches the LLM, and every pending call gets a result
    (an approved tool that no longer exists, or a new message sent instead of a decision, would
    otherwise leave a tool call unanswered, which the API rejects)
  - the sandbox is created before resumed confirmations run (an approved execute_python needs it),
    and only a sandbox the run created itself is killed: a context you pass in keeps its code_env
  - skills_path without code_execution is an error (the prompt would point at files that don't exist)
  - transfer follows Listings 9.12-9.18 (parent and siblings are targets too). The book's final
    package only gives agents with sub_agents a transfer tool, so a specialist could never hand
    back to its router
  - after a transfer, the session is saved with the target's events
"""

from __future__ import annotations

import asyncio
import json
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
        code_execution: str | None = None,  # "e2b"
        skills_path: str | None = None,
        sub_agents: list["Agent"] | None = None,
        disallow_transfer_to_peers: bool = False,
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

        if code_execution not in (None, "e2b"):
            raise ValueError(f"Unknown code_execution {code_execution!r}; only 'e2b' is supported")
        self.code_execution = code_execution
        self.skills_path = skills_path
        self._skills = []
        if skills_path:
            if code_execution != "e2b":
                raise ValueError("skills_path needs code_execution='e2b': skills are files in the sandbox")
            from agent.skills import discover_skills
            self._skills = discover_skills(skills_path)
        self._sandbox_tools: List[FunctionTool] = []
        self.tools = self._setup_tools(tools or [])

        # Ch09: the agent tree (Listing 9.10)
        self.sub_agents = sub_agents or []
        self.disallow_transfer_to_peers = disallow_transfer_to_peers
        self.parent: Optional["Agent"] = None
        self._validate_and_set_sub_agents()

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

        # Ch09: this agent's transfer tool, built once per context (Listing 9.15). Built here, not in
        # __init__, because a sub-agent is constructed before its parent sets `self.parent`.
        if self.name not in context.transfer_tools:
            targets = self._get_transfer_targets()
            if targets:
                from agent.transfer import create_transfer_tool
                context.transfer_tools[self.name] = create_transfer_tool(targets)

        # Ch08: a fresh sandbox per run, unless the caller's context already has one.
        # A slot is held from before creation until after the kill (E2B limits concurrent sandboxes).
        created_sandbox = False
        slot = None
        if self.code_execution == "e2b" and context.code_env is None:
            from agent.tools import code_execution
            slot = code_execution.sandbox_slots()
            await slot.acquire()
            try:
                await self._setup_code_env(context)
            except BaseException:
                slot.release()
                raise
            created_sandbox = True

        try:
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

                # Ch09: hand the whole context to the target and let it finish the run (Listing 9.18)
                if context.transfer_to:
                    target = self._find_agent(context.transfer_to)
                    context.transfer_to = None
                    if target is not None:
                        result = await target.run(context=context, verbose=verbose)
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
        finally:
            # Sandboxes cost money while they run. Note: a run that pauses for confirmation also
            # ends here, so sandbox state (variables, files) does not survive into the resumed run.
            if created_sandbox and context.code_env is not None:
                await self._kill_code_env(context)
            if slot is not None:
                slot.release()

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
        if self.name in context.transfer_tools:  # Ch09 (Listing 9.17)
            transfer_tool = context.transfer_tools[self.name]
            tools_dict[transfer_tool.name] = transfer_tool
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
        if self.name in context.transfer_tools:  # Ch09 (Listing 9.16)
            llm_tools.append(context.transfer_tools[self.name])
        sandbox_prompt = self._get_sandbox_tools_prompt()  # Ch08
        if sandbox_prompt:
            instructions.append(sandbox_prompt)
        if self._skills:
            from agent.skills import generate_skills_prompt
            instructions.append(generate_skills_prompt(self._skills))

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
        collect sandbox_executable tools and add execute_python (Listings 8.11, 8.19),
        and add the MemoryTool if there is a memory_manager (Listing 6.35).

        Sandbox-executable tools stay in the normal tool list too, as in the book, so the model can
        either call them directly or from code in the sandbox."""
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

        # Ch08: report every misconfigured sandbox tool in one error
        invalid_sandbox_tools = []
        for t in tools:
            if not isinstance(t, FunctionTool) or not t.sandbox_executable:
                continue
            if self.code_execution != "e2b":
                invalid_sandbox_tools.append(t.name)
                continue
            self._sandbox_tools.append(t)
        if invalid_sandbox_tools:
            raise ValueError(
                f"Tools {invalid_sandbox_tools} are marked as sandbox_executable "
                "but code_execution is not enabled."
            )
        if self.code_execution == "e2b" and not any(t.name == "execute_python" for t in tools):
            from agent.tools.code_execution import execute_python
            tools.append(execute_python)

        if self.memory_manager:
            from agent.tools.memory_tool import MemoryTool
            tools.append(MemoryTool())

        return tools

    # ------------------------------------------------------------------ ch09: agent tree

    def _validate_and_set_sub_agents(self) -> None:
        """Unique child names, and each child has only one parent (Listing 9.11)."""
        seen_names = set()
        for sub in self.sub_agents:
            if sub.name in seen_names:
                raise ValueError(f"Duplicate sub-agent name: '{sub.name}'")
            seen_names.add(sub.name)
            if sub.parent is not None:
                raise ValueError(f"Agent '{sub.name}' already has parent '{sub.parent.name}'")
            sub.parent = self

    def _get_transfer_targets(self) -> List["Agent"]:
        """Children, then the parent, then siblings unless disallowed (Listing 9.12)."""
        targets = list(self.sub_agents)
        if self.parent:
            targets.append(self.parent)
            if not self.disallow_transfer_to_peers:
                targets.extend(s for s in self.parent.sub_agents if s.name != self.name)
        return targets

    def _find_agent(self, name: str) -> Optional["Agent"]:
        """Find an agent by name anywhere in the tree, starting from the root (Listing 9.13)."""
        root = self
        while root.parent:
            root = root.parent
        return root._find_in_subtree(name)

    def _find_in_subtree(self, name: str) -> Optional["Agent"]:
        if self.name == name:
            return self
        for sub in self.sub_agents:
            if found := sub._find_in_subtree(name):
                return found
        return None

    # ------------------------------------------------------------------ ch08: sandbox

    async def _setup_code_env(self, context: ExecutionContext) -> None:
        """Start the sandbox, register sandbox tools, upload skills (Listings 8.12, 8.20, 8.32).
        If any of that fails, kill the sandbox so it doesn't keep running (and billing)."""
        from agent.tools import code_execution
        try:
            context.code_env = await asyncio.to_thread(code_execution.create_sandbox)
            if self._sandbox_tools:
                await self._register_sandbox_tools(context.code_env)
            if self._skills:
                await self._upload_skills_to_sandbox(context.code_env)
        except Exception as e:
            if context.code_env is not None:
                await self._kill_code_env(context)
            raise RuntimeError(f"Failed to set up code execution environment: {e}") from e

    async def _kill_code_env(self, context: ExecutionContext) -> None:
        sandbox, context.code_env = context.code_env, None
        try:
            await asyncio.to_thread(sandbox.kill)
        except Exception as e:  # the sandbox may already be gone (timeout); E2B expires it anyway
            logger.warning(f"Failed to kill sandbox: {e}")

    async def _register_sandbox_tools(self, sandbox) -> None:
        """Run every sandbox tool's source in the sandbox, defining the functions there."""
        combined_source = "\n\n".join(t.get_source_code() for t in self._sandbox_tools)
        result = await asyncio.to_thread(sandbox.run_code, combined_source)
        if result.error:
            raise RuntimeError(f"Failed to register sandbox tools: {result.error.name}: {result.error.value}")

    async def _upload_skills_to_sandbox(self, sandbox) -> None:
        """Copy each skill folder to /home/user/skills/<name>/ in the sandbox."""
        from agent.skills import SANDBOX_SKILLS_PATH
        for skill in self._skills:
            for path in sorted(skill.path.rglob("*")):
                if path.is_file():
                    relative = path.relative_to(skill.path).as_posix()
                    await asyncio.to_thread(
                        sandbox.files.write, f"{SANDBOX_SKILLS_PATH}/{skill.name}/{relative}", path.read_bytes()
                    )

    def _get_sandbox_tools_prompt(self) -> str:
        """System-prompt section listing the functions pre-defined in the sandbox (Listing 8.21)."""
        if not self._sandbox_tools:
            return ""
        tool_definitions = [t.tool_definition for t in self._sandbox_tools]
        tools_json = json.dumps(tool_definitions, indent=2, ensure_ascii=False)
        return (
            "\n\n## Sandbox-Executable Tools\n"
            "The following functions are pre-registered in the sandbox "
            "and can be called directly in your Python code:\n"
            f"{tools_json}"
        )

    def _log_response(self, response: LlmResponse):
        for item in response.content:
            if isinstance(item, Message):
                logger.info(f"[{self.name}] {item.content}")
            elif isinstance(item, ToolCall):
                logger.info(f"[{self.name}] Tool call: {item.name}({item.arguments})")
        if response.error_message:
            logger.warning(f"[{self.name}] LLM error: {response.error_message}")
