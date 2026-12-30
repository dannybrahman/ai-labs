import asyncio
import json

from spectrum import mcp_server

from conftest import CORRECT


def test_serves_both_business_tools_with_schemas():
    tools = {t.name: t for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert set(tools) == {"get_exchange_rate", "submit_answer"}
    assert tools["submit_answer"].inputSchema["properties"]["ids"]["type"] == "array"


def test_submit_answer_writes_the_answer_file(tmp_path, monkeypatch):
    out = tmp_path / "answer.json"
    monkeypatch.setenv("SPECTRUM_ANSWER_FILE", str(out))
    asyncio.run(mcp_server.mcp.call_tool("submit_answer", CORRECT))
    assert json.loads(out.read_text()) == CORRECT
