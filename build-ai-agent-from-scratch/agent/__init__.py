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
ch06  memory/session.py       Session, InMemorySessionManager (multi-turn conversations)
      memory/context_optimizer.py  token counting, sliding window, compaction, summarization
      memory/long_term.py     TaskMemory, TaskMemoryManager (ChromaDB)
      tools/memory_tool.py    MemoryTool: injects past experiences before each LLM call
      context.py, agent.py    + sessions, before_llm_callbacks, pause/resume for confirmation
ch07  planning.py             Task, create_tasks (planning tool), reflection tool
ch08  tools/code_execution.py execute_python, bash_tool, upload_file (E2B sandbox)
      skills.py               SKILL.md discovery and the skills prompt
      tools/base.py           + sandbox_executable tools (source code sent to the sandbox)
      context.py, agent.py    + code_env, code_execution="e2b", skills_path
ch09  workflows/              SequentialWorkflow, ParallelWorkflow, LoopWorkflow
      tools/agent_tool.py     AgentTool: call an agent as a tool (isolated context)
      transfer.py             transfer_to_agent tool
      context.py, agent.py    + sub_agents tree, transfer to children / parent / siblings
ch10  eval/judge.py           LLM-as-judge with structured verdicts, Overall Pass Rate
      eval/gaia.py            + official GAIA scorer, tools used per problem
      tools/file_tools.py     + read_file reads .docx (a gap found by error analysis)
"""

from agent.context import AgentResult, ExecutionContext, PendingToolCall, ToolConfirmation
from agent.types import ContentItem, Event, Message, ToolCall, ToolResult
from agent.llm import LlmClient, LlmRequest, LlmResponse
from agent.agent import Agent
