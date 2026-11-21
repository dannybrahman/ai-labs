"""Shared fakes. Nothing here touches the network."""

from agent.llm import LlmRequest, LlmResponse
from agent.types import Message, ToolCall


class ScriptedLlm:
    """Stands in for LlmClient: returns queued LlmResponses in order and records every request.

    Once the script runs out it repeats the last response, which makes "never stops calling
    tools" scenarios easy to write.
    """

    def __init__(self, *responses: LlmResponse):
        self.responses = list(responses)
        self.requests: list[LlmRequest] = []

    async def generate(self, request: LlmRequest) -> LlmResponse:
        # Copy the contents: the agent rebuilds the list each step, but be safe against aliasing.
        self.requests.append(request.model_copy(update={"contents": list(request.contents)}))
        i = min(len(self.requests) - 1, len(self.responses) - 1)
        return self.responses[i]


def say(text: str) -> LlmResponse:
    return LlmResponse(content=[Message(role="assistant", content=text)])


def call(name: str, id: str = "call_1", **arguments) -> LlmResponse:
    return LlmResponse(content=[ToolCall(tool_call_id=id, name=name, arguments=arguments)])


