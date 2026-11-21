"""Provider-neutral content types (Listings 4.2-4.3).

Why our own types instead of raw API dicts: the agent stores *what happened* (messages,
tool calls, tool results) independent of any provider's wire format. Only `llm.py`
translates to/from the API, so swapping providers never touches the agent loop.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import List, Literal, Union

from pydantic import BaseModel, Field


class Message(BaseModel):
    """A text message in the conversation."""
    type: Literal["message"] = "message"
    role: Literal["system", "user", "assistant"]
    content: str


class ToolCall(BaseModel):
    """LLM's request to execute a tool. `arguments` is already parsed (dict, not a JSON string)."""
    type: Literal["tool_call"] = "tool_call"
    tool_call_id: str
    name: str
    arguments: dict


class ToolResult(BaseModel):
    """Result from tool execution. `tool_call_id` pairs it with the ToolCall that asked for it.
    `status="error"` results are still sent back to the LLM so it can recover."""
    type: Literal["tool_result"] = "tool_result"
    tool_call_id: str
    name: str
    status: Literal["success", "error"]
    content: list


ContentItem = Union[Message, ToolCall, ToolResult]


class Event(BaseModel):
    """One recorded occurrence (a user turn, an LLM response, or a batch of tool results).
    The list of events is the agent's full history; the LLM request is rebuilt from it each step."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    execution_id: str
    timestamp: float = Field(default_factory=lambda: datetime.now().timestamp())
    author: str  # "user" or agent name
    content: List[ContentItem] = Field(default_factory=list)
