"""Invariants for agent.tools (ch03 helpers, ch04 BaseTool/FunctionTool). No network."""

import asyncio
import json
from types import SimpleNamespace as NS

from pydantic import BaseModel

from agent.context import ExecutionContext
from agent.tools import FunctionTool, calculator, function_to_input_schema, function_to_tool_definition, tool, tool_execution
from agent.tools.mcp import _extract_text_content


def run(coro):
    return asyncio.run(coro)


# --- schema generation ------------------------------------------------------------

def test_schema_maps_basic_types_and_required():
    def f(a: str, b: int, c: float = 1.0, d: bool = False):
        """doc"""
    s = function_to_input_schema(f)
    assert {k: v["type"] for k, v in s["properties"].items()} == {"a": "string", "b": "integer", "c": "number", "d": "boolean"}
    assert s["required"] == ["a", "b"]  # only parameters without defaults


def test_schema_hides_context_parameter_from_llm():
    def f(query: str, context=None):
        ...
    assert list(function_to_input_schema(f)["properties"]) == ["query"]


def test_schema_list_items_and_pydantic():
    class Point(BaseModel):
        x: int

    def f(tags: list[str], p: Point):
        ...
    props = function_to_input_schema(f)["properties"]
    assert props["tags"] == {"type": "array", "items": {"type": "string"}, "description": "Parameter: tags"}
    assert props["p"]["properties"]["x"]["type"] == "integer"


def test_schema_known_gap_optional_falls_back_to_string():
    # Documented limitation, not a goal: `int | None` is not recognized as integer.
    def f(n: int | None = None):
        ...
    assert function_to_input_schema(f)["properties"]["n"]["type"] == "string"


def test_no_required_key_when_everything_has_defaults():
    def f(a: int = 1):
        ...
    assert "required" not in function_to_input_schema(f)


def test_tool_definition_envelope_uses_docstring():
    d = function_to_tool_definition(calculator)
    assert d["type"] == "function"
    assert d["function"]["name"] == "calculator"
    assert d["function"]["description"].startswith("Perform basic arithmetic")


# --- raw dispatch (ch03) ---------------------------------------------------------------

def _raw_call(name, **args):
    return NS(id="c1", function=NS(name=name, arguments=json.dumps(args)))


def test_tool_execution_success_and_errors_are_strings():
    box = {"calculator": calculator}
    assert tool_execution(box, _raw_call("calculator", operator="multiply", first_number=3, second_number=4)) == "12"
    assert "Unknown tool" in tool_execution(box, _raw_call("nope"))
    assert "Cannot divide by zero" in tool_execution(box, _raw_call("calculator", operator="divide", first_number=1, second_number=0))


# --- FunctionTool (ch04) -----------------------------------------------------------

def test_function_tool_runs_sync_and_async():
    def add(a: int, b: int) -> int:
        """Add."""
        return a + b

    async def aadd(a: int, b: int) -> int:
        """Add async."""
        return a + b

    ctx = ExecutionContext()
    assert run(FunctionTool(add)(ctx, a=1, b=2)) == 3
    assert run(FunctionTool(aadd)(ctx, a=1, b=2)) == 3


def test_function_tool_injects_context_only_when_declared():
    def remember(key: str, context) -> str:
        """Store a key."""
        context.state[key] = True
        return "ok"

    ctx = ExecutionContext()
    t = FunctionTool(remember)
    assert t.needs_context
    assert run(t(ctx, key="k")) == "ok" and ctx.state == {"k": True}
    assert "context" not in t.tool_definition["function"]["parameters"]["properties"]


def test_function_tool_name_description_and_explicit_definition():
    def f(x: int):
        """  Doc with spaces.  """
    t = FunctionTool(f)
    assert t.name == "f" and t.description == "Doc with spaces."
    custom = {"type": "function", "function": {"name": "g", "description": "", "parameters": {}}}
    t2 = FunctionTool(f, name="g", tool_definition=custom)
    assert t2.name == "g" and t2.tool_definition is custom  # explicit definition is not regenerated


def test_tool_decorator_both_forms():
    @tool
    def a(x: int):
        """A."""

    @tool(name="renamed", description="Custom.")
    def b(x: int):
        """B."""

    assert isinstance(a, FunctionTool) and a.name == "a"
    assert b.name == "renamed" and b.tool_definition["function"]["description"] == "Custom."


# --- MCP helpers ----------------------------------------------------------------------

def test_extract_text_content_keeps_only_text_parts():
    result = NS(content=[NS(text="one"), NS(data=b"img"), NS(text="two")])
    assert _extract_text_content(result) == "one\ntwo"
    assert _extract_text_content(NS(content=None)) == ""


# --- MCP connections ------------------------------------------------------------------

from contextlib import asynccontextmanager

import pytest

from agent.tools import mcp as mcp_mod
from agent.tools.mcp import TAVILY_REMOTE_URL, tavily_connection


def test_tavily_remote_connection_puts_key_in_header_not_url():
    c = tavily_connection(remote=True, api_key="tvly-secret")
    assert c["url"] == TAVILY_REMOTE_URL and "secret" not in c["url"]
    assert c["headers"] == {"Authorization": "Bearer tvly-secret"}


def test_tavily_local_connection_is_the_books_npx_server():
    c = tavily_connection(remote=False, api_key="k")
    assert c["command"] == "npx" and "tavily-mcp@latest" in c["args"] and c["env"] == {"TAVILY_API_KEY": "k"}


def test_open_session_rejects_unknown_connection():
    async def go():
        async with mcp_mod.open_session({"nope": 1}):
            pass
    with pytest.raises(ValueError, match="url.*command"):
        run(go())


class FakeSession:
    """Records what it was asked to do; stands in for an initialized mcp.ClientSession."""
    def __init__(self, log):
        self.log = log

    async def list_tools(self):
        schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
        return NS(tools=[NS(name="tavily-search", description="Search the web.", inputSchema=schema)])

    async def call_tool(self, name, arguments):
        self.log.append(("call", name, arguments))
        return NS(content=[NS(text=f"results for {arguments['query']}")])


def test_load_mcp_tools_wraps_each_tool_and_reconnects_per_call(monkeypatch):
    log = []

    @asynccontextmanager
    async def fake_open_session(connection):
        log.append(("open", connection["url"]))
        yield FakeSession(log)

    monkeypatch.setattr(mcp_mod, "open_session", fake_open_session)
    conn = tavily_connection(remote=True, api_key="k")

    tools = run(mcp_mod.load_mcp_tools(conn))
    assert [t.name for t in tools] == ["tavily-search"]
    d = tools[0].tool_definition["function"]
    assert d["description"] == "Search the web." and d["parameters"]["required"] == ["query"]  # inputSchema passes through

    out = run(tools[0](ExecutionContext(), query="kipchoge"))
    assert out == "results for kipchoge"
    assert log == [("open", TAVILY_REMOTE_URL), ("open", TAVILY_REMOTE_URL), ("call", "tavily-search", {"query": "kipchoge"})]
