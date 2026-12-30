"""See exactly what the model would receive on the first call, without calling it.

We intercept ChatAnthropic just before it sends the HTTP request, keep the payload, and
abort. Works for p1-p3 (they all use ChatAnthropic). OpenCode (p4) is a separate program,
so its first request can only be measured from the token counts it reports.
"""
from __future__ import annotations

from contextlib import contextmanager

import anthropic
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage

from .common import MODEL, TASK


class _Captured(Exception):
    pass


@contextmanager
def _intercept():
    box = {}
    original = ChatAnthropic._create

    def fake_create(self, payload):
        box["payload"] = payload
        raise _Captured

    ChatAnthropic._create = fake_create
    try:
        yield box
    finally:
        ChatAnthropic._create = original


def first_request(point: str) -> dict:
    """The payload p1, p2 or p3 would send first: model, system, tools, messages, ..."""
    from . import p1_parts, p2_framework, p3_harness_fw

    model = ChatAnthropic(model=MODEL, max_tokens=16000)
    starters = {
        "p1": lambda: p1_parts.run_loop(model.bind_tools(p1_parts.TOOLS)),
        "p2": lambda: p2_framework.build_graph(model.bind_tools(p1_parts.TOOLS)).invoke(
            {"messages": [HumanMessage(TASK)]}),
        "p3": lambda: p3_harness_fw.build_agent(model).invoke({"messages": [HumanMessage(TASK)]}),
    }
    with _intercept() as box:
        try:
            starters[point]()
        except Exception:  # _Captured, possibly wrapped by the framework
            if "payload" not in box:
                raise
    return box["payload"]


def count_tokens(payload: dict) -> int:
    """Exact input tokens for a payload, from the (free) token counting endpoint."""
    kwargs = {k: payload[k] for k in ("system", "tools", "messages") if k in payload}
    return anthropic.Anthropic().messages.count_tokens(model=MODEL, **kwargs).input_tokens
