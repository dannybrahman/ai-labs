"""Invariants for the ReAct Agent, driven by a scripted fake LLM (see conftest.py)."""

import asyncio
from typing import Literal

from pydantic import BaseModel

from agent import Agent, ExecutionContext
from agent.llm import LlmResponse
from agent.tools import FunctionTool, calculator
from agent.types import Message, ToolCall, ToolResult
from conftest import ScriptedLlm, call, say


def run(agent, text="q", **kw):
    return asyncio.run(agent.run(text, **kw))


def kinds(event):
    return [type(c).__name__ for c in event.content]


def test_plain_answer_finishes_in_one_step():
    llm = ScriptedLlm(say("Paris"))
    result = run(Agent(model=llm))
    assert result.output == "Paris"
    assert result.context.current_step == 1
    assert [e.author for e in result.context.events] == ["user", "agent"]
    assert llm.requests[0].tool_choice is None  # no tools -> no tool_choice


def test_tool_loop_event_sequence_and_result_pairing():
    llm = ScriptedLlm(call("calculator", "c1", operator="multiply", first_number=1234, second_number=5678), say("7006652"))
    result = run(Agent(model=llm, tools=[calculator], instructions="be brief"))
    events = result.context.events

    assert result.output == "7006652" and result.context.current_step == 2
    assert [kinds(e) for e in events] == [["Message"], ["ToolCall"], ["ToolResult"], ["Message"]]
    tr = events[2].content[0]
    assert tr.status == "success" and tr.content == [7006652] and tr.tool_call_id == "c1"

    # Step 2's request contains the whole history, in order, and the instructions
    second = llm.requests[1]
    assert [type(c).__name__ for c in second.contents] == ["Message", "ToolCall", "ToolResult"]
    assert second.instructions == ["be brief"] and second.tool_choice == "auto"


def test_plain_functions_are_wrapped_as_function_tools():
    agent = Agent(model=ScriptedLlm(say("x")), tools=[calculator, FunctionTool(calculator, name="calc2")])
    assert all(isinstance(t, FunctionTool) for t in agent.tools)
    assert [t.name for t in agent.tools] == ["calculator", "calc2"]


def test_unknown_tool_becomes_error_result_and_loop_continues():
    llm = ScriptedLlm(call("does_not_exist"), say("sorry"))
    result = run(Agent(model=llm, tools=[calculator]))
    tr = result.context.events[2].content[0]
    assert tr.status == "error" and "not found" in tr.content[0]
    assert result.output == "sorry"


def test_tool_exception_becomes_error_result():
    llm = ScriptedLlm(call("calculator", operator="divide", first_number=1, second_number=0), say("can't"))
    result = run(Agent(model=llm, tools=[calculator]))
    tr = result.context.events[2].content[0]
    assert tr.status == "error" and "Cannot divide by zero" in tr.content[0]


def test_parallel_tool_calls_all_get_results_in_one_event():
    both = LlmResponse(content=[
        ToolCall(tool_call_id="a", name="calculator", arguments=dict(operator="add", first_number=1, second_number=1)),
        ToolCall(tool_call_id="b", name="calculator", arguments=dict(operator="add", first_number=2, second_number=2)),
    ])
    result = run(Agent(model=ScriptedLlm(both, say("done")), tools=[calculator]))
    results = result.context.events[2].content
    assert [(r.tool_call_id, r.content) for r in results] == [("a", [2]), ("b", [4])]


def test_max_steps_stops_a_model_that_never_finishes():
    llm = ScriptedLlm(call("calculator", operator="add", first_number=1, second_number=1))  # repeats forever
    result = run(Agent(model=llm, tools=[calculator], max_steps=3))
    assert result.output is None
    assert result.context.current_step == 3 and len(llm.requests) == 3


def test_llm_error_does_not_crash_but_burns_steps():
    # Known weakness of the book's ch04 loop: an error response has no content, so
    # final_result stays None and the agent keeps retrying until max_steps.
    llm = ScriptedLlm(LlmResponse(error_message="401"))
    result = run(Agent(model=llm, max_steps=4))
    assert result.output is None and len(llm.requests) == 4


class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float


def test_structured_output_via_final_answer_tool():
    llm = ScriptedLlm(call("final_answer", output={"sentiment": "positive", "confidence": 0.9}))
    agent = Agent(model=llm, output_type=Sentiment)
    result = run(agent)

    assert [t.name for t in agent.tools] == ["final_answer"]
    assert llm.requests[0].tool_choice == "required"
    schema = agent.tools[0].tool_definition["function"]["parameters"]
    assert schema["required"] == ["output"] and "sentiment" in schema["properties"]["output"]["properties"]
    assert result.output == Sentiment(sentiment="positive", confidence=0.9)


def test_structured_output_validation_error_lets_model_retry():
    llm = ScriptedLlm(
        call("final_answer", "bad", output={"sentiment": "ecstatic", "confidence": 0.9}),
        call("final_answer", "good", output={"sentiment": "positive", "confidence": 0.9}),
    )
    result = run(Agent(model=llm, output_type=Sentiment))
    first = result.context.events[2].content[0]
    assert first.status == "error"  # pydantic rejected "ecstatic"
    assert result.output.sentiment == "positive" and result.context.current_step == 2


def test_passing_context_in_continues_the_same_history():
    llm = ScriptedLlm(say("hi"))
    ctx = ExecutionContext()
    run(Agent(model=llm), "first", context=ctx)
    assert [e.author for e in ctx.events] == ["user", "agent"]
    assert all(e.execution_id == ctx.execution_id for e in ctx.events)
