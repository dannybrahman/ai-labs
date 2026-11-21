"""MCP tools as FunctionTools (Listings 3.23, 4.7-4.8).

The MCP inputSchema is already JSON Schema, so it drops straight into the tool definition.

Two transports, picked by the connection dict:
  local  {"command": "npx", "args": [...], "env": {...}}   -> stdio: starts the server as a subprocess (the book's way)
  remote {"url": "https://...", "headers": {...}}          -> streamable HTTP: talks to a hosted server

Design tradeoff (from the book): each tool call opens a fresh connection. Simple and stateless.
For a local server that means starting a process per call (seconds); for a remote one it is one
HTTP handshake, which is why evals default to the remote Tavily server.
"""

import os
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

from agent.tools.base import BaseTool, FunctionTool
from agent.tools.helpers import format_tool_definition

TAVILY_REMOTE_URL = "https://mcp.tavily.com/mcp/"


def tavily_connection(remote: bool = True, api_key: str | None = None) -> dict:
    """Connection dict for Tavily's MCP server.

    The remote key goes in an Authorization header, not the `?tavilyApiKey=` URL form,
    because URLs end up in logs and tracebacks.
    """
    key = api_key or os.environ.get("TAVILY_API_KEY", "")
    if remote:
        return {"url": TAVILY_REMOTE_URL, "headers": {"Authorization": f"Bearer {key}"}}
    return {"command": "npx", "args": ["-y", "tavily-mcp@latest"], "env": {"TAVILY_API_KEY": key}}


@asynccontextmanager
async def open_session(connection: dict):
    """Open an initialized MCP ClientSession over stdio or streamable HTTP, based on the connection dict."""
    if "url" in connection:
        async with create_mcp_http_client(headers=connection.get("headers")) as http:
            async with streamable_http_client(connection["url"], http_client=http) as (read, write, _session_id):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    yield session
    elif "command" in connection:
        params = StdioServerParameters(
            command=connection["command"], args=connection.get("args", []), env=connection.get("env")
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session
    else:
        raise ValueError("MCP connection needs either 'url' (remote) or 'command' (local)")


def _extract_text_content(result) -> str:
    """Extract plain text from an MCP CallToolResult (ignores images and other non-text parts)."""
    parts = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text is not None:
            parts.append(text)
    return "\n".join(parts)


def _create_mcp_tool(mcp_tool, connection: dict) -> FunctionTool:
    """Create a FunctionTool that wraps an MCP tool. Each call opens its own session."""

    async def call_mcp(**kwargs):
        async with open_session(connection) as session:
            result = await session.call_tool(mcp_tool.name, kwargs)
            return _extract_text_content(result)

    tool_definition = format_tool_definition(mcp_tool.name, mcp_tool.description, mcp_tool.inputSchema)
    return FunctionTool(func=call_mcp, name=mcp_tool.name, description=mcp_tool.description, tool_definition=tool_definition)


async def load_mcp_tools(connection: dict) -> list[BaseTool]:
    """Connect once to list the server's tools; each becomes a FunctionTool."""
    async with open_session(connection) as session:
        mcp_tools = await session.list_tools()
    return [_create_mcp_tool(t, connection) for t in mcp_tools.tools]


def mcp_tools_to_openai_format(mcp_tools) -> list[dict]:
    """Convert MCP tool definitions to OpenAI tool format (Listing 3.23)."""
    return [format_tool_definition(t.name, t.description, t.inputSchema) for t in mcp_tools.tools]


@asynccontextmanager
async def mcp_connection(connection: dict):
    """Keep one MCP session open for several calls: `async with mcp_connection(conn) as session: ...`."""
    async with open_session(connection) as session:
        yield session
