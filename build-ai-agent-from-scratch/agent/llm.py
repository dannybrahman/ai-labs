"""LLM communication layer (Listings 4.9-4.13): the only place that knows the API's wire format.

LlmRequest  = what to send (instructions, our ContentItems, tools)
LlmClient   = translate to OpenAI-style messages -> call LiteLLM -> translate back
LlmResponse = our ContentItems, plus an error message instead of a raised exception

Ch06 adds LlmRequest.model_id (for token counting), append_instructions() (used by context
summarization and memory injection) and LlmClient.ask() (one-shot prompt with optional
structured output, used by long-term memory).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Type, Union

from litellm import acompletion
from pydantic import BaseModel, Field

from agent.tools.base import BaseTool
from agent.types import ContentItem, Message, ToolCall, ToolResult


class LlmRequest(BaseModel):
    """Request object for LLM calls."""
    model_config = {"arbitrary_types_allowed": True}

    instructions: List[str] = Field(default_factory=list)
    contents: List[ContentItem] = Field(default_factory=list)
    tools: List[BaseTool] = Field(default_factory=list)
    tool_choice: Optional[str] = None  # None | "auto" | "required"
    model_id: Optional[str] = None     # lets count_tokens pick the right tokenizer

    def append_instructions(self, text: str) -> None:
        """Add one more system instruction (sent after the existing ones)."""
        self.instructions.append(text)


class LlmResponse(BaseModel):
    """Response object from LLM calls."""
    content: List[ContentItem] = Field(default_factory=list)
    error_message: Optional[str] = None
    usage_metadata: Dict[str, Any] = Field(default_factory=dict)


def build_messages(request: LlmRequest) -> List[dict]:
    """Convert LlmRequest to API message format (Listing 4.12).

    The API wants every tool call from one model turn inside a *single* assistant message,
    but we store each ToolCall as its own item, so consecutive calls get merged here.
    """
    messages = []

    for instruction in request.instructions:
        messages.append({"role": "system", "content": instruction})

    for item in request.contents:
        if isinstance(item, Message):
            messages.append({"role": item.role, "content": item.content})

        elif isinstance(item, ToolCall):
            tool_call_dict = {
                "id": item.tool_call_id,
                "type": "function",
                "function": {"name": item.name, "arguments": json.dumps(item.arguments)},
            }
            if messages and messages[-1]["role"] == "assistant":
                messages[-1].setdefault("tool_calls", []).append(tool_call_dict)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": [tool_call_dict]})

        elif isinstance(item, ToolResult):
            messages.append({
                "role": "tool",
                "tool_call_id": item.tool_call_id,
                "content": str(item.content[0]) if item.content else "",
            })

    return messages


class LlmClient:
    """Provider adapter. `**config` is passed through to LiteLLM (e.g. temperature)."""

    def __init__(self, model: str, **config):
        self.model = model
        self.config = config

    async def generate(self, request: LlmRequest) -> LlmResponse:
        """One LLM call. Never raises: failures come back as `error_message` with empty content."""
        try:
            messages = build_messages(request)
            tools = [t.tool_definition for t in request.tools] if request.tools else None
            response = await acompletion(
                model=self.model,
                messages=messages,
                tools=tools,
                **({"tool_choice": request.tool_choice} if request.tool_choice else {}),
                **self.config,
            )
            return self._parse_response(response)
        except Exception as e:
            return LlmResponse(error_message=str(e))

    async def ask(self, prompt: str, response_format: Optional[Type[BaseModel]] = None) -> Union[str, BaseModel]:
        """One-shot prompt. With response_format, ask for JSON matching the schema and validate it.

        Raises on API errors or invalid JSON (unlike generate()), so callers decide what a failure means.
        """
        if response_format is not None:
            schema_text = json.dumps(response_format.model_json_schema())
            instruction = f"{prompt}\n\nRespond ONLY with valid JSON matching this schema:\n{schema_text}"
        else:
            instruction = prompt

        request = LlmRequest(
            model_id=self.model,
            instructions=[instruction],
            contents=[Message(role="user", content="Please respond.")],
        )
        response = await self.generate(request)
        if response.error_message:
            raise RuntimeError(f"LLM request failed: {response.error_message}")

        text = next((item.content for item in response.content if isinstance(item, Message)), "")
        if response_format is None:
            return text

        # Models sometimes wrap JSON in a ```json fence despite the instruction
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned.rsplit("```", 1)[0]
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].lstrip()
        return response_format.model_validate_json(cleaned.strip())

    def _build_messages(self, request: LlmRequest) -> List[dict]:
        return build_messages(request)

    def _parse_response(self, response) -> LlmResponse:
        """Convert API response to LlmResponse (Listing 4.13). Text first, then tool calls."""
        choice = response.choices[0]
        content_items = []

        if choice.message.content:
            content_items.append(Message(role="assistant", content=choice.message.content))

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                content_items.append(ToolCall(
                    tool_call_id=tc.id,
                    name=tc.function.name,
                    arguments=json.loads(tc.function.arguments),
                ))

        return LlmResponse(
            content=content_items,
            usage_metadata={
                "input_tokens": response.usage.prompt_tokens,
                "output_tokens": response.usage.completion_tokens,
            },
        )
