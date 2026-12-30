from langchain_core.messages import HumanMessage

from spectrum.common import result_from_messages
from spectrum.p3_harness_fw import build_agent

from conftest import CORRECT, ai, call


def test_offers_builtin_tools_plus_ours(scripted):
    model = scripted([ai(text="done")])
    build_agent(model).invoke({"messages": [HumanMessage("task")]})
    tools = set(model.offered_tools)
    assert {"get_exchange_rate", "submit_answer"} <= tools  # ours
    assert {"ls", "read_file", "write_file", "task"} <= tools  # the harness's


def test_reads_workspace_through_its_own_file_tool(scripted):
    model = scripted([ai(call("read_file", {"file_path": "/orders.csv"}, "r1")), ai(text="done")])
    state = build_agent(model).invoke({"messages": [HumanMessage("task")]})
    tool_result = state["messages"][2]
    assert tool_result.type == "tool" and "1001" in tool_result.content


def test_writes_are_denied(scripted):
    model = scripted([ai(call("write_file", {"file_path": "/hack.txt", "content": "x"}, "w1")),
                      ai(text="done")])
    state = build_agent(model).invoke({"messages": [HumanMessage("task")]})
    from spectrum.common import WORKSPACE
    assert not (WORKSPACE / "hack.txt").exists()
    assert state["messages"][2].type == "tool"  # the agent was told, not crashed


def test_stop_on_submit_uses_return_direct(scripted):
    model = scripted([ai(call("submit_answer", CORRECT, "s1")), ai(text="closing words")])
    state = build_agent(model, stop_on_submit=True).invoke({"messages": [HumanMessage("task")]})
    r = result_from_messages("p3", state["messages"])
    assert r.steps == 1 and r.answer == CORRECT
