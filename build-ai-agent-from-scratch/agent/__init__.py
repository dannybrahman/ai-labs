"""Reusable agent components built up chapter by chapter.

Book: *Build an AI Agent (From Scratch)* — Jungjun Hur & Younghee Song (Manning).
Mirrors the book's `scratch_agents` package, but named `agent` so it never shadows
the book's own code if you clone the reference repo into the same venv.

ch02  eval/gaia.py            no-tools GAIA baseline
ch03  tools/helpers.py        function -> tool definition, dispatch
      tools/{calculator,search,mcp}.py
ch04  types.py, context.py    content items, events, ExecutionContext
      tools/base.py           BaseTool / FunctionTool / @tool
      llm.py                  LlmRequest / LlmClient / LlmResponse
      agent.py                the ReAct Agent
      utils.py                display_trace
ch05  rag.py                  embeddings, chunking, vector search
      tools/file_tools.py     unzip / list / read files, analyze images, audio, PDFs
      callbacks.py            approval (human in the loop), search-result compression
      agent.py                + before/after tool callbacks
"""

from agent.context import AgentResult, ExecutionContext
from agent.types import ContentItem, Event, Message, ToolCall, ToolResult
from agent.llm import LlmClient, LlmRequest, LlmResponse
from agent.agent import Agent
