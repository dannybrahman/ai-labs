"""Ch07 invariants: planning and reflection tools, and how the agent loop carries them. No network."""

import asyncio

import pytest

import main
from agent import Agent
from agent.llm import LlmResponse
from agent.planning import Task, create_tasks, reflection
from agent.tools import tool
from agent.types import Message, ToolCall, ToolResult
from conftest import ScriptedLlm, call, say


def run_tool(t, **kwargs):
    return asyncio.run(t.execute(None, **kwargs)) if hasattr(t, "execute") else t(**kwargs)


def tool_results(result):
    return [c for e in result.context.events for c in e.content if isinstance(c, ToolResult)]


# --- Task and create_tasks -----------------------------------------------------------------

def test_task_renders_a_checklist_marker_per_status():
    assert str(Task(content="find pace", status="pending")) == "[ ] find pace"
    assert str(Task(content="find pace", status="in_progress")) == "[>] **find pace**"
    assert str(Task(content="find pace", status="completed")) == "[x] ~~find pace~~"


def test_create_tasks_schema_exposes_the_task_shape():
    params = create_tasks.tool_definition["function"]["parameters"]
    tasks = params["properties"]["tasks"]
    assert params["required"] == ["tasks"]
    assert tasks["type"] == "array"
    item = tasks["items"]
    assert set(item["properties"]) == {"content", "status"}
    assert item["properties"]["status"]["enum"] == ["pending", "in_progress", "completed"]


def test_create_tasks_accepts_the_dicts_an_llm_sends():
    out = run_tool(create_tasks, tasks=[
        {"content": "a", "status": "completed"},
        {"content": "b", "status": "in_progress"},
        {"content": "c", "status": "pending"},
    ])
    assert out.splitlines() == ["[x] ~~a~~", "[>] **b**", "[ ] c"]


def test_create_tasks_rejects_unknown_status():
    with pytest.raises(Exception):
        run_tool(create_tasks, tasks=[{"content": "a", "status": "done"}])


# --- reflection ----------------------------------------------------------------------------

def test_reflection_echoes_analysis_and_flags_replans():
    assert run_tool(reflection, analysis="ok so far") == "Reflection recorded: ok so far"
    assert run_tool(reflection, analysis="wrong source", need_replan=True) == \
        "Reflection recorded (REPLAN NEEDED): wrong source"
    params = reflection.tool_definition["function"]["parameters"]
    assert params["required"] == ["analysis"]                      # need_replan has a default
    assert params["properties"]["need_replan"]["type"] == "boolean"


# --- in the agent loop ---------------------------------------------------------------------

def test_plan_stays_in_context_for_later_steps():
    plan = [{"content": "search", "status": "in_progress"}, {"content": "answer", "status": "pending"}]
    llm = ScriptedLlm(call("create_tasks", tasks=plan), say("done"))
    result = asyncio.run(Agent(model=llm, tools=[create_tasks]).run("q"))

    [tr] = tool_results(result)
    assert tr.status == "success" and tr.content == ["[>] **search**\n[ ] answer"]
    second_request = llm.requests[1].contents
    assert any(isinstance(c, ToolResult) and c.name == "create_tasks" for c in second_request)


def test_failing_tool_then_reflection_then_recovery():
    """Listing 7.6 in miniature: the failure becomes an error result the model can reflect on."""
    @tool
    def get_wikipedia_page(title: str) -> str:
        """Get a Wikipedia page by title."""
        raise RuntimeError("Wikipedia service is temporarily unavailable")

    @tool
    def search_web(query: str) -> str:
        """Search."""
        return "perigee: about 363,300 km"

    llm = ScriptedLlm(
        call("get_wikipedia_page", id="c1", title="Moon"),
        call("reflection", id="c2", analysis="Wikipedia is down; use search.", need_replan=True),
        call("search_web", id="c3", query="moon perigee distance"),
        say("About 363,300 km."),
    )
    result = asyncio.run(Agent(model=llm, tools=[get_wikipedia_page, search_web, reflection]).run("q"))

    wiki, refl, search = tool_results(result)
    assert wiki.status == "error" and "temporarily unavailable" in wiki.content[0]
    assert refl.content == ["Reflection recorded (REPLAN NEEDED): Wikipedia is down; use search."]
    assert search.status == "success"
    assert result.output == "About 363,300 km."
    # Every result answers the call made just before it (the API would reject anything else).
    calls = [c.tool_call_id for e in result.context.events for c in e.content if isinstance(c, ToolCall)]
    assert calls == [wiki.tool_call_id, refl.tool_call_id, search.tool_call_id]


def test_planning_and_reflection_cost_steps():
    """These tools spend steps without touching the world: max_steps still ends the run."""
    llm = ScriptedLlm(call("reflection", analysis="thinking"))   # repeats forever
    result = asyncio.run(Agent(model=llm, tools=[reflection], max_steps=3).run("q"))
    assert len(tool_results(result)) == 3


# --- main.py -------------------------------------------------------------------------------

def names(tools):
    return [getattr(t, "name", None) or t.__name__ for t in tools]


def test_plan_and_reflect_flags_add_tools():
    assert names(asyncio.run(main.build_tools("search", plan=True))) == ["calculator", "search_web", "create_tasks"]
    assert names(asyncio.run(main.build_tools("search", reflect=True))) == ["calculator", "search_web", "reflection"]
    assert names(asyncio.run(main.build_tools("search", files=True, plan=True, reflect=True)))[-2:] == \
        ["create_tasks", "reflection"]


@pytest.mark.parametrize("flag", ["--plan", "--reflect"])
def test_plan_and_reflect_need_an_agent(capsys, flag):
    with pytest.raises(SystemExit):
        main.main(["eval", "--tools", "none", flag])
    assert "need an agent" in capsys.readouterr().err
