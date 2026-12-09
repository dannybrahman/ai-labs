"""Tool callbacks (Listings 5.26-5.30): hook into act() without changing the agent loop.

before_tool_callback(context, tool_call)   -> None to proceed, or a value to use *instead* of running the tool
after_tool_callback(context, tool_result)  -> None to keep the result, or a replacement ToolResult
"""

import json

from agent.context import ExecutionContext
from agent.rag import fixed_length_chunking, get_embeddings, vector_search
from agent.types import ToolCall, ToolResult

DANGEROUS_TOOLS = ["delete_file", "send_email", "execute_sql"]

# The book only matches "search_web"; the hosted Tavily MCP server calls its tool "tavily_search"
# (the local npx server: "tavily-search"). All three take a "query" argument.
SEARCH_TOOL_NAMES = ("search_web", "tavily_search", "tavily-search")
COMPRESS_THRESHOLD_CHARS = 2000


def approval_callback(context: ExecutionContext, tool_call: ToolCall):
    """Human in the loop: ask before running a dangerous tool. A denial is returned as the
    tool's result, so the LLM learns it was refused instead of the run crashing."""
    if tool_call.name not in DANGEROUS_TOOLS:
        return None

    print("\n⚠️ Dangerous tool execution requested")
    print(f"Tool: {tool_call.name}")
    print(f"Arguments: {tool_call.arguments}")

    response = input("Do you want to execute? (y/n): ").lower().strip()
    if response == 'y':
        print("✅ Approved. Executing...\n")
        return None
    print("❌ Denied. Skipping execution.\n")
    return f"User denied execution of {tool_call.name}"


def search_compressor(context: ExecutionContext, tool_result: ToolResult):
    """Keep only the 3 chunks of a long search result that are closest to the search query.

    Uses the notebook's Listing 5.29: search_web returns a *list*, so it is serialized before
    measuring. (The book's package version measured len(list), which is never >= 2000,
    so it never compressed.)
    """
    if tool_result.name not in SEARCH_TOOL_NAMES or not tool_result.content:
        return None

    original_content = tool_result.content[0]
    if not isinstance(original_content, str):
        original_content = json.dumps(original_content, ensure_ascii=False)

    if len(original_content) < COMPRESS_THRESHOLD_CHARS:
        return None

    query = _extract_search_query(context, tool_result.tool_call_id)
    if not query:
        return None

    chunks = fixed_length_chunking(original_content, chunk_size=500, overlap=50)
    embeddings = get_embeddings(chunks)
    results = vector_search(query, chunks, embeddings, top_k=3)
    compressed = "\n\n".join(r['chunk'] for r in results)

    return ToolResult(
        tool_call_id=tool_result.tool_call_id,
        name=tool_result.name,
        status="success",
        content=[compressed],
    )


def _extract_search_query(context: ExecutionContext, tool_call_id: str) -> str:
    """Find the query of the search call that produced this result (matched by tool_call_id)."""
    for event in context.events:
        for item in event.content:
            if isinstance(item, ToolCall) and item.name in SEARCH_TOOL_NAMES and item.tool_call_id == tool_call_id:
                return item.arguments.get("query", "")
    return ""
