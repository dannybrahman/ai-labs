"""Point 1: PARTS LIBRARY (LangChain integrations). We write the loop by hand.

What LangChain gives us here:
- `ChatAnthropic`: one interface to the model (same job as the book's `LlmClient`)
- `@tool`: turns a typed, docstringed function into the tool schema (the "menu")
- `bind_tools`: a copy of the model that sends that menu on every call
- message classes (`HumanMessage`, `ToolMessage`)

What we write ourselves: the loop, tool dispatch, error handling, and the step cap.
Compare this file with the book's `agent/agent.py` ReAct loop: same shape.
"""
from __future__ import annotations

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from . import common, file_tools
from .common import MAX_STEPS, MODEL, TASK, Result, result_from_messages

TOOLS = [tool(f) for f in (file_tools.list_files, file_tools.read_file,
                           common.get_exchange_rate, common.submit_answer)]


def run_loop(model_with_tools, task: str = TASK, max_steps: int = MAX_STEPS,
             stop_on_submit: bool = False) -> list:
    """The ReAct loop: call the model; if it asked for tools, run them and loop; else stop.

    Takes an already tool-bound model so tests can pass a scripted fake.
    stop_on_submit: end right after submit_answer runs, skipping the model's closing
    message (experiment 6). Here that's one `if`, because we own the loop.
    Returns the full message list (the agent's whole "memory" of the run).
    """
    by_name = {t.name: t for t in TOOLS}
    messages = [HumanMessage(task)]
    for _ in range(max_steps):
        ai = model_with_tools.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:  # no tool requested: the model is done
            break
        # Every tool_call must get exactly one ToolMessage with the matching id,
        # or the next API call is rejected.
        for tc in ai.tool_calls:
            try:
                output = by_name[tc["name"]].invoke(tc["args"])
            except Exception as e:  # report errors to the model instead of crashing
                output = f"Error: {e}"
            messages.append(ToolMessage(str(output), tool_call_id=tc["id"]))
        if stop_on_submit and any(tc["name"] == "submit_answer" for tc in ai.tool_calls):
            break
    return messages


def run(task: str = TASK, stop_on_submit: bool = False) -> Result:
    model = ChatAnthropic(model=MODEL, max_tokens=16000)
    messages = run_loop(model.bind_tools(TOOLS), task, stop_on_submit=stop_on_submit)
    return result_from_messages("p1_parts", messages)


if __name__ == "__main__":
    print(run().summary())
