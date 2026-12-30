"""Point 2: AGENT FRAMEWORK (LangGraph). We draw the loop; the runtime executes it.

Compare with p1: the loop body is the same (call model -> run tools -> repeat), but it is
now *declared* as a graph instead of written as a `for` loop:

    START -> agent --(tool_calls?)--> tools -> agent ...
                   +--(no tool_calls)--> END

What LangGraph adds that p1 doesn't have: the runtime layer. With a checkpointer, the
state is saved after every node, so a run can be inspected step by step, resumed after a
crash, or paused for human approval (interrupts). The tools and the prompt are still ours.
"""
from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .common import MAX_STEPS, MODEL, TASK, Result, result_from_messages
from .p1_parts import TOOLS  # same tools as p1: only the loop's form changes


def build_graph(model_with_tools, checkpointer=None, stop_on_submit: bool = False,
                interrupt_before: list[str] | None = None):
    """Declare the ReAct loop as a graph. Takes a tool-bound model so tests can pass a fake.

    stop_on_submit: after the tools node, go to END if submit_answer just ran (experiment 6).
        We still own the loop's shape, so this is one more conditional edge.
    interrupt_before: node names to pause before, e.g. ["tools"] for human approval of
        every tool call (experiment 5). Needs a checkpointer, to save the paused state.
    """

    def agent(state: MessagesState):
        # A node returns a *state update*; MessagesState appends returned messages.
        return {"messages": [model_with_tools.invoke(state["messages"])]}

    def after_tools(state: MessagesState):
        last_ai = next(m for m in reversed(state["messages"]) if m.type == "ai")
        submitted = any(tc["name"] == "submit_answer" for tc in last_ai.tool_calls)
        return END if submitted else "agent"

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))  # prebuilt dispatch
    g.add_edge(START, "agent")
    # The conditional edge replaces p1's `if not ai.tool_calls: break`.
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    if stop_on_submit:
        g.add_conditional_edges("tools", after_tools, {"agent": "agent", END: END})
    else:
        g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)


def make_config(thread_id: str) -> dict:
    # Each agent or tools node is one "super-step"; one loop iteration = 2 of them.
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 2 * MAX_STEPS + 1}


def run_with_graph(task: str = TASK, thread_id: str = "p2-demo", **graph_kwargs):
    """Run once and also return the compiled graph and config, to inspect checkpoints."""
    model = ChatAnthropic(model=MODEL, max_tokens=16000).bind_tools(TOOLS)
    graph = build_graph(model, checkpointer=InMemorySaver(), **graph_kwargs)
    config = make_config(thread_id)
    final_state = graph.invoke({"messages": [HumanMessage(task)]}, config)
    return result_from_messages("p2_framework", final_state["messages"]), graph, config


def run(task: str = TASK, stop_on_submit: bool = False) -> Result:
    return run_with_graph(task, stop_on_submit=stop_on_submit)[0]


if __name__ == "__main__":
    print(run().summary())
