"""Context optimization (Listings 6.1-6.7): keep the request under a token budget.

Storage vs. presentation: these strategies edit the LlmRequest built for *this* call.
context.events (the full history) is never changed, so nothing is lost permanently.

Strategies, cheapest first:
  sliding window  drop the middle, keep the first user message and the last N items
  compaction      replace bulky tool results with a short pointer ("re-read if needed")
  summarization   replace old items with an LLM-written summary (costs an extra LLM call)
ContextOptimizer applies compaction, then summarization, only while over the threshold.

Changed from the book: cut points never separate a ToolResult from its ToolCall
(`_safe_cut`). The book's slicing can keep a tool result whose call was cut off, and the
API rejects a tool message that doesn't follow its tool call (HTTP 400).

Known limits of the book's design, kept as-is (good things to measure with `main.py eval`):
  - compaction also compacts the *newest* tool result, before the model has read it
  - the request is rebuilt from all events every step, so summarization re-summarizes
    from the start on every step above the threshold (one extra LLM call per step)
"""

from __future__ import annotations

import inspect
import json
from typing import TYPE_CHECKING, Dict, List, Optional

from agent.context import ExecutionContext
from agent.types import ContentItem, Message, ToolCall, ToolResult

if TYPE_CHECKING:
    from agent.llm import LlmClient, LlmRequest, LlmResponse


def create_optimizer_callback(apply_optimization, threshold: int = 50000):
    """Wrap a strategy as a before_llm_callback that only runs above `threshold` tokens (Listing 6.1)."""

    async def callback(context: ExecutionContext, request: "LlmRequest") -> Optional["LlmResponse"]:
        if count_tokens(request) < threshold:
            return None
        result = apply_optimization(context, request)
        if inspect.isawaitable(result):
            await result
        return None  # None = still call the LLM, with the edited request

    return callback


def count_tokens(request: "LlmRequest") -> int:
    """Approximate token count of a request (Listing 6.4): messages, tool calls, and tool definitions.
    The +4 per message is an estimate of the role/separator overhead."""
    import tiktoken

    from agent.llm import build_messages

    try:
        encoding = tiktoken.encoding_for_model(request.model_id or "gpt-5.5")
    except KeyError:
        encoding = tiktoken.get_encoding("o200k_base")

    total_tokens = 0
    for message in build_messages(request):
        total_tokens += 4
        if message.get("content"):
            total_tokens += len(encoding.encode(str(message["content"])))
        for tool_call in message.get("tool_calls") or []:
            func = tool_call.get("function", {})
            if func.get("name"):
                total_tokens += len(encoding.encode(func["name"]))
            if func.get("arguments"):
                total_tokens += len(encoding.encode(func["arguments"]))

    for tool in request.tools or []:
        if tool.tool_definition:
            total_tokens += len(encoding.encode(json.dumps(tool.tool_definition)))
    return total_tokens


def _first_user_index(contents: List[ContentItem]) -> int | None:
    for i, item in enumerate(contents):
        if isinstance(item, Message) and item.role == "user":
            return i
    return None


def _safe_cut(contents: List[ContentItem], idx: int) -> int:
    """Move a cut point earlier until contents[idx:] starts with a whole tool batch.

    A batch is [ToolCall, ToolCall, ..., ToolResult, ToolResult, ...]. Starting in the
    middle would leave ToolResults without their ToolCalls, which the API rejects.
    """
    while 0 < idx < len(contents) and isinstance(contents[idx], ToolResult):
        idx -= 1
    while 0 < idx < len(contents) and isinstance(contents[idx], ToolCall) and isinstance(contents[idx - 1], ToolCall):
        idx -= 1
    return idx


def apply_sliding_window(context: ExecutionContext, request: "LlmRequest", window_size: int = 20) -> None:
    """Keep everything up to the first user message, plus the last ~window_size items (Listing 6.2).
    The window may grow slightly so a tool batch is never split."""
    contents = request.contents
    user_idx = _first_user_index(contents)
    if user_idx is None:
        return

    preserved = contents[: user_idx + 1]
    remaining = contents[user_idx + 1:]
    if len(remaining) > window_size:
        remaining = remaining[_safe_cut(remaining, len(remaining) - window_size):]
    request.contents = preserved + remaining


# Tools to compress ToolCall arguments
TOOLCALL_COMPACTION_RULES = {
    "create_file": "[Content saved to file]",
}

# Tools to compress ToolResult content ({file_path}/{query} come from the matching ToolCall)
TOOLRESULT_COMPACTION_RULES = {
    "read_file": "File content from {file_path}. Re-read if needed.",
    "search_web": "Search results processed. Query: {query}. Re-search if needed.",
    "tavily_search": "Search results processed. Query: {query}. Re-search if needed.",
}


def apply_compaction(context: ExecutionContext, request: "LlmRequest") -> None:
    """Replace bulky tool calls/results with short reference messages (Listing 6.5).
    Lossless in the sense that the agent can re-run the tool to get the content back."""
    tool_call_args: Dict[str, Dict] = {}
    compacted = []

    for item in request.contents:
        if isinstance(item, ToolCall):
            tool_call_args[item.tool_call_id] = item.arguments
            if item.name in TOOLCALL_COMPACTION_RULES:
                compressed_args = {
                    k: TOOLCALL_COMPACTION_RULES[item.name] if k == "content" else v
                    for k, v in item.arguments.items()
                }
                compacted.append(ToolCall(tool_call_id=item.tool_call_id, name=item.name, arguments=compressed_args))
            else:
                compacted.append(item)

        elif isinstance(item, ToolResult) and item.name in TOOLRESULT_COMPACTION_RULES:
            args = tool_call_args.get(item.tool_call_id, {})
            compressed_content = TOOLRESULT_COMPACTION_RULES[item.name].format(
                file_path=args.get("file_path", args.get("path", "unknown")),
                query=args.get("query", "unknown"),
            )
            compacted.append(ToolResult(
                tool_call_id=item.tool_call_id, name=item.name, status=item.status, content=[compressed_content],
            ))
        else:
            compacted.append(item)

    request.contents = compacted


SUMMARIZATION_PROMPT = """You are summarizing an AI agent's work progress.

Given the following execution history, extract:
1. Key findings: Important information discovered
2. Tools used: List of tools that were called
3. Current status: What has been accomplished and what remains

Be concise. Focus on information that will help the agent continue its work.

Execution History:
{history}

Provide a structured summary."""


async def apply_summarization(
    context: ExecutionContext,
    request: "LlmRequest",
    llm_client: "LlmClient",
    keep_recent: int = 5,
) -> None:
    """Replace old items with an LLM summary placed in the instructions (Listing 6.6).
    Keeps the first user message and the last ~keep_recent items verbatim."""
    contents = request.contents
    user_idx = _first_user_index(contents)
    if user_idx is None:
        return

    last_summary_idx = context.state.get("last_summary_idx", user_idx)
    summary_start = last_summary_idx + 1
    summary_end = _safe_cut(contents, len(contents) - keep_recent)
    if summary_end <= summary_start:
        return

    preserved_start = contents[: last_summary_idx + 1]
    preserved_end = contents[summary_end:]
    to_summarize = contents[summary_start:summary_end]

    summary = await generate_summary(llm_client, format_history_for_summary(to_summarize))
    request.append_instructions(f"[Previous work summary]\n{summary}")
    request.contents = preserved_start + preserved_end
    context.state["last_summary_idx"] = len(preserved_start) - 1


def format_history_for_summary(items: List[ContentItem]) -> str:
    """ContentItems -> short text lines (messages cut at 500 chars, tool results at 200)."""
    lines = []
    for item in items:
        if isinstance(item, Message):
            lines.append(f"[{item.role}]: {item.content[:500]}...")
        elif isinstance(item, ToolCall):
            lines.append(f"[Tool Call]: {item.name}({item.arguments})")
        elif isinstance(item, ToolResult):
            content_preview = str(item.content[0])[:200] if item.content else ""
            lines.append(f"[Tool Result]: {item.name} -> {content_preview}...")
    return "\n".join(lines)


async def generate_summary(llm_client: "LlmClient", history: str) -> str:
    from agent.llm import LlmRequest

    request = LlmRequest(
        instructions=[SUMMARIZATION_PROMPT.format(history=history)],
        contents=[Message(role="user", content="Please summarize.")],
    )
    response = await llm_client.generate(request)
    return next((item.content for item in response.content if isinstance(item, Message)), "")


class ContextOptimizer:
    """Hierarchical optimizer (Listing 6.7): compaction first (free), summarization only if still over budget.
    Register it as a before_llm_callback."""

    def __init__(
        self,
        llm_client: "LlmClient",
        token_threshold: int = 50000,
        enable_compaction: bool = True,
        enable_summarization: bool = True,
        keep_recent: int = 5,
    ):
        self.llm_client = llm_client
        self.token_threshold = token_threshold
        self.enable_compaction = enable_compaction
        self.enable_summarization = enable_summarization
        self.keep_recent = keep_recent

    async def __call__(self, context: ExecutionContext, request: "LlmRequest") -> Optional["LlmResponse"]:
        if count_tokens(request) < self.token_threshold:
            return None
        if self.enable_compaction:
            apply_compaction(context, request)
            if count_tokens(request) < self.token_threshold:
                return None
        if self.enable_summarization:
            await apply_summarization(context, request, self.llm_client, self.keep_recent)
        return None
