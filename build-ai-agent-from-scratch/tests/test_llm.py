"""Invariants for agent.llm: translation to/from the API format. acompletion is faked."""

import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from agent import llm
from agent.llm import LlmClient, LlmRequest, build_messages
from agent.tools import FunctionTool, calculator
from agent.types import Message, ToolCall, ToolResult


def tc(id, name="calculator", **args):
    return ToolCall(tool_call_id=id, name=name, arguments=args)


def test_instructions_become_system_messages_first():
    req = LlmRequest(instructions=["A", "B"], contents=[Message(role="user", content="hi")])
    assert [(m["role"], m["content"]) for m in build_messages(req)] == [("system", "A"), ("system", "B"), ("user", "hi")]


def test_parallel_tool_calls_merge_into_one_assistant_message():
    req = LlmRequest(contents=[
        Message(role="user", content="q"),
        tc("c1", a=1), tc("c2", a=2),
        ToolResult(tool_call_id="c1", name="calculator", status="success", content=[3]),
        ToolResult(tool_call_id="c2", name="calculator", status="error", content=["boom"]),
    ])
    msgs = build_messages(req)
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "tool"]
    calls = msgs[1]["tool_calls"]
    assert [c["id"] for c in calls] == ["c1", "c2"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"a": 1}  # arguments go back as a JSON string
    assert msgs[1]["content"] is None
    assert [(m["tool_call_id"], m["content"]) for m in msgs[2:]] == [("c1", "3"), ("c2", "boom")]


def test_text_then_tool_call_share_one_assistant_message():
    req = LlmRequest(contents=[Message(role="assistant", content="Let me compute."), tc("c1")])
    msgs = build_messages(req)
    assert len(msgs) == 1 and msgs[0]["content"] == "Let me compute." and len(msgs[0]["tool_calls"]) == 1


def test_empty_tool_result_content_becomes_empty_string():
    req = LlmRequest(contents=[ToolResult(tool_call_id="c1", name="x", status="success", content=[])])
    assert build_messages(req)[0]["content"] == ""


def fake_api_response(content=None, tool_calls=()):
    msg = NS(content=content, tool_calls=[
        NS(id=i, function=NS(name=n, arguments=json.dumps(a))) for i, n, a in tool_calls
    ] or None)
    return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=11, completion_tokens=7))


def test_parse_response_text_first_then_tool_calls_with_parsed_args():
    r = LlmClient("m")._parse_response(fake_api_response("thinking", [("c1", "calculator", {"operator": "add"})]))
    assert isinstance(r.content[0], Message) and isinstance(r.content[1], ToolCall)
    assert r.content[1].arguments == {"operator": "add"}
    assert r.usage_metadata == {"input_tokens": 11, "output_tokens": 7}


@pytest.fixture
def fake_acompletion(monkeypatch):
    calls = []
    state = {"reply": fake_api_response("ok")}

    async def fake(**kw):
        calls.append(kw)
        if isinstance(state["reply"], Exception):
            raise state["reply"]
        return state["reply"]

    monkeypatch.setattr(llm, "acompletion", fake)
    return NS(calls=calls, state=state)


def test_generate_sends_tool_definitions_and_tool_choice_only_when_set(fake_acompletion):
    client = LlmClient("m", temperature=0)
    tool = FunctionTool(calculator)
    asyncio.run(client.generate(LlmRequest(contents=[Message(role="user", content="q")], tools=[tool], tool_choice="auto")))
    asyncio.run(client.generate(LlmRequest(contents=[Message(role="user", content="q")])))
    with_tools, without = fake_acompletion.calls
    assert with_tools["tools"] == [tool.tool_definition] and with_tools["tool_choice"] == "auto"
    assert without["tools"] is None and "tool_choice" not in without
    assert with_tools["temperature"] == 0  # **config passes through


def test_generate_never_raises(fake_acompletion):
    fake_acompletion.state["reply"] = RuntimeError("401 bad key")
    r = asyncio.run(LlmClient("m").generate(LlmRequest()))
    assert r.content == [] and "401" in r.error_message
