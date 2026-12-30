"""Point 3: HARNESS FRAMEWORK (Deep Agents). The loop is given; we configure and extend it.

Compare with p1/p2: no loop, no graph, no file tools written by us. We hand over
- our *business* tools (exchange rate, submit_answer),
- a filesystem backend rooted at the workspace (its built-in file tools use it),
- a permission rule (no writes).
Deep Agents brings the rest: the loop, file tools (ls, read_file, write_file, edit_file,
delete, glob, grep), a `task` tool for subagents, and prompt caching. In deepagents 0.7
it adds no system prompt of its own; its instructions live in those tool descriptions.
It is built on LangGraph, so the result is the same kind of compiled graph as p2, just
one we didn't draw.
"""
from __future__ import annotations

from deepagents import FilesystemPermission, create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from .common import MODEL, TASK, WORKSPACE, Result, get_exchange_rate, result_from_messages, submit_answer


def build_agent(model, stop_on_submit: bool = False):
    """stop_on_submit: end the run right after submit_answer (experiment 6).

    We can't edit the loop here; the only lever is an option the framework anticipated:
    a `return_direct` tool ends the agent's run as soon as it has executed.
    """
    submit = tool(submit_answer, return_direct=True) if stop_on_submit else submit_answer
    return create_deep_agent(
        model=model,
        tools=[get_exchange_rate, submit],  # only OUR tools; file tools are built in
        backend=FilesystemBackend(root_dir=WORKSPACE, virtual_mode=True),  # "/" = workspace
        permissions=[FilesystemPermission(operations=["write"], paths=["/**"], mode="deny")],
    )


def run(task: str = TASK, stop_on_submit: bool = False) -> Result:
    agent = build_agent(ChatAnthropic(model=MODEL, max_tokens=16000), stop_on_submit)
    # The harness owns the loop, so our only cap is LangGraph's super-step limit.
    state = agent.invoke({"messages": [HumanMessage(task)]}, {"recursion_limit": 100})
    return result_from_messages("p3_harness_fw", state["messages"])


if __name__ == "__main__":
    print(run().summary())
