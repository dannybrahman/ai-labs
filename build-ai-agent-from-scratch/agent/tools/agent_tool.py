"""AgentTool: wrap an Agent as a tool (Ch 9, Listing 9.8).

Context isolation is the point. The sub-agent runs in a fresh ExecutionContext that holds only the
delegated request. Its searches, failed attempts and tool results never enter the caller's
context: only `result.output` comes back, as one tool result. The cost is that the sub-agent
knows nothing the request doesn't tell it.

Changes from the book:
  - an agent without a description gets "Agent: <name>" instead of an empty tool description
  - if the sub-agent stops without an answer (max_steps), the caller gets a message saying so,
    instead of a tool result of None
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Type

from pydantic import BaseModel

from agent.context import ExecutionContext
from agent.tools.base import BaseTool
from agent.tools.helpers import format_tool_definition

if TYPE_CHECKING:
    from agent.agent import Agent


class AgentTool(BaseTool):
    """Adapter that wraps an Agent as a tool."""

    def __init__(
        self,
        agent: "Agent",
        input_schema: Type[BaseModel] | None = None,
    ):
        self.agent = agent
        self.input_schema = input_schema

        if input_schema:
            # Structured input: the caller fills in named fields instead of one free-text request
            parameters = input_schema.model_json_schema()
            parameters.pop("$defs", None)
            parameters.pop("title", None)
        else:
            parameters = {
                "type": "object",
                "properties": {
                    "request": {
                        "type": "string",
                        "description": "The task or question to delegate"
                    }
                },
                "required": ["request"]
            }

        description = agent.description or f"Agent: {agent.name}"
        tool_def = format_tool_definition(agent.name, description, parameters)
        super().__init__(name=agent.name, description=description, tool_definition=tool_def)

    async def execute(self, context: ExecutionContext, **kwargs) -> Any:
        if self.input_schema:
            # Validate with Pydantic, then hand the sub-agent the fields as a JSON string
            validated = self.input_schema.model_validate(kwargs)
            request = validated.model_dump_json(exclude_none=True)
        else:
            request = kwargs.get("request", str(kwargs))

        # A new run, so a new context: the caller's history is not passed down
        result = await self.agent.run(request)
        if result.output is None:
            return f"Agent '{self.agent.name}' stopped without an answer (status: {result.status})."
        return result.output
