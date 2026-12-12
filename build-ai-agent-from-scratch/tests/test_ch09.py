"""Ch09 invariants: workflows, AgentTool, the agent tree and transfer. Scripted LLMs only."""

import asyncio

import pytest
from pydantic import BaseModel

import main
from agent import Agent, ExecutionContext
from agent.llm import LlmResponse
from agent.tools import AgentTool, tool
from agent.transfer import create_transfer_tool
from agent.types import Message, ToolCall, ToolResult
from agent.workflows import LoopWorkflow, ParallelWorkflow, ParallelWorkflowIncomplete, SequentialWorkflow
from conftest import ScriptedLlm, call, say


def run(agent, *args, **kwargs):
    return asyncio.run(agent.run(*args, **kwargs))


def messages(request):
    """(role, text) for every Message in a request, in order."""
    return [(c.role, c.content) for c in request.contents if isinstance(c, Message)]


def authors(result):
    return [e.author for e in result.context.events]


# --- SequentialWorkflow ------------------------------------------------------------------------

def test_sequential_passes_the_context_along():
    llm1, llm2 = ScriptedLlm(say("draft")), ScriptedLlm(say("final"))
    a = Agent(model=llm1, name="writer", instructions="Write.")
    b = Agent(model=llm2, name="editor", instructions="Edit.")
    result = run(SequentialWorkflow([a, b]), "topic")

    assert result.output == "final"
    assert authors(result) == ["user", "writer", "editor"]
    # The editor gets no new message: it sees the user input and the writer's draft, under its own instructions
    assert messages(llm2.requests[0]) == [("user", "topic"), ("assistant", "draft")]
    assert llm2.requests[0].instructions == ["Edit."]


def test_sequential_resets_step_budget_per_agent():
    tool_loop = ScriptedLlm(call("noop"), call("noop"), say("a done"))

    @tool
    def noop() -> str:
        """Do nothing."""
        return "ok"

    a = Agent(model=tool_loop, name="a", tools=[noop], max_steps=3)
    b = Agent(model=ScriptedLlm(say("b done")), name="b", max_steps=1)   # 1 step left over would be 0 without the reset
    assert run(SequentialWorkflow([a, b]), "q").output == "b done"


# --- ParallelWorkflow --------------------------------------------------------------------------

class GateLlm(ScriptedLlm):
    """Waits until every branch has started. Run sequentially, this would never finish."""

    def __init__(self, gate, n, text):
        super().__init__(say(text))
        self.gate, self.n = gate, n

    async def generate(self, request):
        self.gate.append(1)
        while len(self.gate) < self.n:
            await asyncio.sleep(0.001)
        return await super().generate(request)


def test_parallel_runs_concurrently_and_merges():
    async def go():
        gate = []
        agents = [Agent(model=GateLlm(gate, 3, f"answer {i}"), name=f"a{i}") for i in range(3)]
        return await asyncio.wait_for(ParallelWorkflow(agents).run("q"), timeout=2)

    result = asyncio.run(go())
    assert result.output == "[a0]\nanswer 0\n\n[a1]\nanswer 1\n\n[a2]\nanswer 2"
    assert authors(result) == ["user", "a0", "a1", "a2"]          # user message only once


def test_parallel_branches_do_not_see_each_other():
    llms = [ScriptedLlm(say("x")), ScriptedLlm(say("y"))]
    run(ParallelWorkflow([Agent(model=llms[0], name="a"), Agent(model=llms[1], name="b")]), "q")
    assert all(messages(l.requests[0]) == [("user", "q")] for l in llms)


def test_parallel_failure_keeps_partial_results():
    class Boom(ScriptedLlm):
        async def generate(self, request):
            raise RuntimeError("provider down")

    wf = ParallelWorkflow([Agent(model=ScriptedLlm(say("ok")), name="good"), Agent(model=Boom(), name="bad")])
    with pytest.raises(ParallelWorkflowIncomplete) as exc:
        run(wf, "q")
    statuses = {name: r.status for name, r in exc.value.branch_results}
    assert statuses == {"good": "complete", "bad": "error"}
    assert exc.value.branch_errors[0][0] == "bad"


# --- LoopWorkflow ------------------------------------------------------------------------------

def test_loop_stops_on_condition_and_is_bounded():
    seen = []

    def approved(result, iteration):
        seen.append(iteration)
        return "APPROVED" in str(result.output)

    writer = Agent(model=ScriptedLlm(say("v1"), say("v2")), name="writer")
    critic = Agent(model=ScriptedLlm(say("needs work"), say("APPROVED")), name="critic")
    result = run(LoopWorkflow([writer, critic], stop_condition=approved, max_iterations=5), "write")
    assert result.output == "APPROVED" and seen == [1, 2]
    assert authors(result) == ["user", "writer", "critic", "writer", "critic"]

    never = LoopWorkflow([Agent(model=ScriptedLlm(say("no")), name="x")], stop_condition=lambda r, i: False,
                         max_iterations=3)
    assert authors(run(never, "q")).count("x") == 3


# --- AgentTool ---------------------------------------------------------------------------------

def test_agent_tool_isolates_context_and_returns_only_the_output():
    @tool
    def search(query: str) -> str:
        """Search."""
        return "LOTS OF RAW SEARCH TEXT"

    sub_llm = ScriptedLlm(call("search", query="x"), say("short summary"))
    researcher = Agent(model=sub_llm, name="researcher", description="Researches.", tools=[search])
    boss_llm = ScriptedLlm(call("researcher", request="find x"), say("done"))
    boss = Agent(model=boss_llm, name="boss", tools=[AgentTool(researcher)])
    result = run(boss, "big question with private details")

    assert messages(sub_llm.requests[0]) == [("user", "find x")]        # nothing from the boss's history
    [tr] = [c for e in result.context.events for c in e.content if isinstance(c, ToolResult)]
    assert tr.content == ["short summary"]
    assert "LOTS OF RAW SEARCH TEXT" not in str(boss_llm.requests[-1].contents)


def test_agent_tool_schema_and_structured_input():
    class Spec(BaseModel):
        language: str
        task: str

    coder_llm = ScriptedLlm(say("code"))
    coder = Agent(model=coder_llm, name="coder")
    default = AgentTool(coder)
    assert default.tool_definition["function"]["parameters"]["required"] == ["request"]
    assert default.description == "Agent: coder"                        # no empty description

    structured = AgentTool(coder, input_schema=Spec)
    assert set(structured.tool_definition["function"]["parameters"]["properties"]) == {"language", "task"}
    asyncio.run(structured.execute(ExecutionContext(), language="python", task="sort"))
    assert messages(coder_llm.requests[0]) == [("user", '{"language":"python","task":"sort"}')]


def test_agent_tool_reports_no_answer():
    stuck = Agent(model=ScriptedLlm(call("missing_tool")), name="stuck", max_steps=2)
    out = asyncio.run(AgentTool(stuck).execute(ExecutionContext(), request="q"))
    assert out == "Agent 'stuck' stopped without an answer (status: complete)."


def test_workflow_can_be_a_tool_and_a_sub_agent():
    wf = SequentialWorkflow([Agent(model=ScriptedLlm(say("w")), name="w")], name="pipeline", description="Runs it.")
    assert AgentTool(wf).description == "Runs it."
    router = Agent(model=ScriptedLlm(say("x")), name="router", sub_agents=[wf])
    assert wf.parent is router


# --- agent tree --------------------------------------------------------------------------------

def leaf(name, *responses, **kw):
    return Agent(model=ScriptedLlm(*(responses or (say(name),))), name=name, description=f"{name} expert", **kw)


def test_tree_validation():
    with pytest.raises(ValueError, match="Duplicate sub-agent name"):
        Agent(model=ScriptedLlm(say("x")), sub_agents=[leaf("a"), leaf("a")])
    shared = leaf("shared")
    Agent(model=ScriptedLlm(say("x")), name="p1", sub_agents=[shared])
    with pytest.raises(ValueError, match="already has parent 'p1'"):
        Agent(model=ScriptedLlm(say("x")), name="p2", sub_agents=[shared])


def test_transfer_targets_and_lookup():
    math, code = leaf("math"), leaf("code")
    lonely = leaf("lonely", disallow_transfer_to_peers=True)
    deep = leaf("deep")
    nested = Agent(model=ScriptedLlm(say("x")), name="nested", sub_agents=[deep])
    root = Agent(model=ScriptedLlm(say("x")), name="router", sub_agents=[math, code, lonely, nested])

    assert [a.name for a in root._get_transfer_targets()] == ["math", "code", "lonely", "nested"]
    assert [a.name for a in math._get_transfer_targets()] == ["router", "code", "lonely", "nested"]
    assert [a.name for a in lonely._get_transfer_targets()] == ["router"]
    assert deep._find_agent("code") is code and math._find_agent("deep") is deep
    assert root._find_agent("nobody") is None


def test_transfer_tool_enum_and_first_request_wins():
    t = create_transfer_tool([leaf("math"), leaf("code")])
    params = t.tool_definition["function"]["parameters"]["properties"]["agent_name"]
    assert params["enum"] == ["math", "code"]
    assert "math: math expert" in t.description

    ctx = ExecutionContext()
    assert asyncio.run(t.execute(ctx, agent_name="poet")).startswith("Error: 'poet' is not valid")
    assert asyncio.run(t.execute(ctx, agent_name="math")) == "Transferring to math..."
    assert asyncio.run(t.execute(ctx, agent_name="code")) == "Transfer already requested to math"
    assert ctx.transfer_to == "math"


def test_transfer_hands_over_the_shared_context():
    math = leaf("math", say("42"))
    router_llm = ScriptedLlm(call("transfer_to_agent", agent_name="math"))
    router = Agent(model=router_llm, name="router", sub_agents=[math, leaf("code")])
    result = run(router, "what is 6*7?")

    assert result.output == "42"
    assert authors(result) == ["user", "router", "router", "math"]       # call, result, answer
    math_request = math.model.requests[0]
    assert messages(math_request) == [("user", "what is 6*7?")]          # the original question...
    assert any(isinstance(c, ToolCall) and c.name == "transfer_to_agent" for c in math_request.contents)
    # ...and math can transfer back to its parent or to its sibling
    math_transfer = [t for t in math_request.tools if t.name == "transfer_to_agent"]
    assert math_transfer[0].tool_definition["function"]["parameters"]["properties"]["agent_name"]["enum"] == \
        ["router", "code"]


def test_transfer_ping_pong_is_bounded_by_shared_steps():
    a = Agent(model=ScriptedLlm(call("transfer_to_agent", agent_name="b")), name="a", max_steps=6)
    b = leaf("b", call("transfer_to_agent", agent_name="a"), max_steps=6)
    a.sub_agents = [b]
    a._validate_and_set_sub_agents()
    result = run(a, "q")
    assert result.output is None and result.context.current_step == 6
    assert sum(1 for e in result.context.events for c in e.content if isinstance(c, ToolCall)) == 6


def test_transfer_saves_the_session():
    from agent.memory import InMemorySessionManager

    sm = InMemorySessionManager()
    math = leaf("math", say("42"))
    router = Agent(model=ScriptedLlm(call("transfer_to_agent", agent_name="math")), name="router",
                   sub_agents=[math], session_manager=sm)
    run(router, "q", session_id="s")
    session = asyncio.run(sm.get_or_create("s"))
    assert [e.author for e in session.events][-1] == "math"


# --- main.py -----------------------------------------------------------------------------------

def test_researcher_flag_wraps_search_in_an_agent_tool():
    tools = asyncio.run(main.build_tools("search", researcher_model="gpt-5.4-mini"))
    names = [getattr(t, "name", None) or t.__name__ for t in tools]
    assert names == ["calculator", "researcher"]
    researcher = tools[1].agent
    assert [t.name for t in researcher.tools] == ["search_web"]


def test_researcher_needs_an_agent(capsys):
    with pytest.raises(SystemExit):
        main.main(["eval", "--tools", "none", "--researcher"])
    assert "need an agent" in capsys.readouterr().err
