"""ExecutionContext: the agent's central storage for one run (Listing 4.4, 4.17).

Everything the loop needs lives here (events, step counter, scratch state, final result),
so a run can be inspected, traced, or resumed by passing the same context back in.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from agent.types import Event


@dataclass
class ExecutionContext:
    """Central storage for all execution state."""

    execution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    events: List[Event] = field(default_factory=list)
    current_step: int = 0
    state: Dict[str, Any] = field(default_factory=dict)
    final_result: Optional[str | BaseModel] = None

    def add_event(self, event: Event):
        """Append an event to the execution history."""
        self.events.append(event)

    def increment_step(self):
        """Move to the next execution step."""
        self.current_step += 1


@dataclass
class AgentResult:
    """Result of an agent execution: the answer plus the full context, for debugging."""
    output: Any  # str | BaseModel | None (None if max_steps hit first)
    context: ExecutionContext
