"""ExecutionContext: the agent's central storage for one run (Listings 4.4, 4.17, 6.11, 6.15-6.17).

Everything the loop needs lives here (events, step counter, scratch state, final result),
so a run can be inspected, traced, or resumed by passing the same context back in.

Ch06 adds:
  - session / session_manager: events and state that survive across run() calls
  - memory_manager: long-term memory the MemoryTool reads from
  - PendingToolCall / ToolConfirmation and AgentResult.status for pause-and-resume

Ch08 adds code_env: the E2B sandbox for this run (Listing 8.9), used by the code execution tools.

Ch09 adds transfer_to / transfer_tools (Listings 9.14-9.18). transfer_to is set by the transfer
tool and read by run(). transfer_tools caches one transfer tool per agent name: it can't be built
when the agent is constructed, because the agent's parent doesn't exist yet at that point.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from agent.types import Event, ToolCall


@dataclass
class ExecutionContext:
    """Central storage for all execution state."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    events: List[Event] = field(default_factory=list)
    current_step: int = 0
    state: Dict[str, Any] = field(default_factory=dict)
    final_result: Optional[str | BaseModel] = None
    # Ch06
    session: Optional[Any] = None          # agent.memory.Session
    session_manager: Optional[Any] = None  # agent.memory.BaseSessionManager
    memory_manager: Optional[Any] = None   # agent.memory.TaskMemoryManager
    # Ch08
    code_env: Optional[Any] = None         # e2b_code_interpreter.Sandbox
    # Ch09
    transfer_to: Optional[str] = None                             # agent name requested this step
    transfer_tools: Dict[str, Any] = field(default_factory=dict)  # agent name -> its transfer tool

    def add_event(self, event: Event):
        """Append an event to the execution history."""
        self.events.append(event)

    def increment_step(self):
        """Move to the next execution step."""
        self.current_step += 1


@dataclass
class AgentResult:
    """Result of an agent execution: the answer plus the full context, for debugging.

    status="pending_confirmation" means the run paused before a tool that needs approval;
    resume with agent.run(session_id=..., tool_confirmations=[...]).
    """
    output: Any  # str | BaseModel | None (None if max_steps hit first, or paused)
    context: ExecutionContext
    status: str = "complete"  # "complete" | "pending_confirmation" | "error"
    pending_tool_calls: list = field(default_factory=list)


class PendingToolCall(BaseModel):
    """A tool call awaiting user confirmation (Listing 6.15)."""
    tool_call: ToolCall
    confirmation_message: str


class ToolConfirmation(BaseModel):
    """User's decision on a pending tool call (Listing 6.16).
    modified_arguments are merged over the original arguments."""
    tool_call_id: str
    approved: bool
    modified_arguments: dict | None = None
    reason: str | None = None
