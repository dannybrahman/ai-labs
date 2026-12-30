from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from spectrum.common import result_from_messages
from spectrum.p2_framework import build_graph, make_config

from conftest import CORRECT


def run_graph(model, **kwargs):
    graph = build_graph(model, checkpointer=InMemorySaver(), **kwargs)
    config = make_config("t")
    state = graph.invoke({"messages": [HumanMessage("task")]}, config)
    return graph, config, state


def test_same_behaviour_as_p1(scripted):
    _, _, state = run_graph(scripted())
    r = result_from_messages("p2", state["messages"])
    assert r.steps == 4 and r.correct


def test_graph_shape():
    graph = build_graph(None)  # the model isn't called while building
    assert set(graph.get_graph().nodes) == {"__start__", "agent", "tools", "__end__"}


def test_a_checkpoint_after_every_node(scripted):
    graph, config, _ = run_graph(scripted())
    history = list(graph.get_state_history(config))
    # empty start + the input + 4 agent nodes + 3 tools nodes
    assert len(history) == 1 + 1 + 4 + 3
    assert history[0].next == ()  # newest checkpoint: nothing left to run


def test_stop_on_submit_ends_after_the_tools_node(scripted):
    _, _, state = run_graph(scripted(), stop_on_submit=True)
    r = result_from_messages("p2", state["messages"])
    assert r.steps == 3 and r.answer == CORRECT


def test_interrupt_before_tools_pauses_then_resumes(scripted):
    graph, config, state = run_graph(scripted(), interrupt_before=["tools"])
    snap = graph.get_state(config)
    assert snap.next == ("tools",)  # paused: the first tool calls are pending approval
    pending = snap.values["messages"][-1].tool_calls
    assert [tc["name"] for tc in pending] == ["read_file", "read_file"]
    # Approve by resuming with None (no new input); it pauses again before the next tools node.
    graph.invoke(None, config)
    assert graph.get_state(config).next == ("tools",)
