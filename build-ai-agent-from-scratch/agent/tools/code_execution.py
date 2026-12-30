"""Code execution in an E2B sandbox (Ch 8, Listings 8.13, 8.24, 8.25).

The agent writes code instead of picking one predefined tool per step. The code runs in a remote
E2B sandbox (a small VM): it can't touch this machine, and it keeps state (variables, files)
between calls for the length of the run. The Agent creates the sandbox in run() and stores it as
`context.code_env`; these tools get it through the injected `context`.

Changes from the book:
  - execute_python formats the Execution as readable text. The book returns
    `json.dumps(execution.to_json())`, but to_json() already returns a JSON string, so the model
    got a double-encoded string full of escaped quotes. Images and other binary results (base64,
    often 50-100 KB for one plot) are replaced by a short note instead of being put in the context,
    and terminal color codes are stripped from tracebacks.
  - bash_tool uses Listing 8.24's format (stdout / stderr / exit code). E2B raises
    CommandExitException on a non-zero exit, so that case is formatted like any other result:
    a failing command is information for the model, not a crash.
  - upload_file is Listing 8.25 (checks the local path first).
  - The E2B SDK is synchronous; every sandbox call goes through asyncio.to_thread so one agent's
    sandbox doesn't block the other problems running concurrently in the GAIA eval.
  - At most MAX_CONCURRENT_SANDBOXES sandboxes are open at once (per event loop). E2B's free plan
    refuses more than 10 concurrent sandboxes with a 429; the first `--code` GAIA run lost 29 of
    60 problems to that before any LLM call. Runs wait for a free slot instead.
    Caveat: an agent holds its slot while it waits on an AgentTool sub-agent; if both use code
    execution and every slot is held by a waiting parent, they deadlock. Keep nesting shallow.
"""

from __future__ import annotations

import asyncio
import os
import re

from agent.context import ExecutionContext
from agent.tools.base import tool

SANDBOX_TIMEOUT = 300           # seconds the sandbox lives (Listing 8.12); E2B kills it after that
MAX_CONCURRENT_SANDBOXES = 8    # E2B free plan allows 10; leave headroom for notebooks running alongside
MAX_OUTPUT_CHARS = 20_000       # cap on one tool result, so a huge print can't flood the context
BINARY_FORMATS = ("png", "jpeg", "pdf", "svg", "html", "javascript")
ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")  # E2B tracebacks are colored for terminals


_slots: dict = {}  # event loop -> Semaphore (a Semaphore is bound to the loop it is first used on)


def sandbox_slots() -> asyncio.Semaphore:
    """The semaphore limiting open sandboxes for the running event loop."""
    loop = asyncio.get_running_loop()
    if loop not in _slots:
        _slots[loop] = asyncio.Semaphore(MAX_CONCURRENT_SANDBOXES)
    return _slots[loop]


def create_sandbox(timeout: int = SANDBOX_TIMEOUT):
    """Start an E2B sandbox (needs E2B_API_KEY). A module function so tests can replace it."""
    from e2b_code_interpreter import Sandbox
    return Sandbox.create(timeout=timeout)


def _require_sandbox(context: ExecutionContext):
    if context is None or context.code_env is None:
        raise RuntimeError("No code execution environment available.")
    return context.code_env


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... [truncated {len(text) - MAX_OUTPUT_CHARS} chars]"


def format_execution(execution) -> str:
    """Turn an E2B Execution into what the model needs: printed output, the cell's value, the error."""
    parts = []
    stdout = "".join(execution.logs.stdout)
    stderr = "".join(execution.logs.stderr)
    if stdout:
        parts.append(f"[stdout]\n{stdout.rstrip()}")
    if stderr:
        parts.append(f"[stderr]\n{stderr.rstrip()}")
    for result in execution.results:
        binary = [f for f in BINARY_FORMATS if getattr(result, f, None)]
        if result.text is not None:
            parts.append(f"[result]\n{result.text}")
        if binary:
            parts.append(f"[display] {', '.join(binary)} output produced (not shown; save it to a file to use it)")
    if execution.error:
        err = execution.error
        traceback = ANSI_ESCAPE.sub("", err.traceback or "").strip().splitlines()
        tail = "\n".join(traceback[-8:])  # the last frames carry the useful part
        parts.append(f"[error] {err.name}: {err.value}" + (f"\n{tail}" if tail else ""))
    return _truncate("\n\n".join(parts) if parts else "[no output]")


@tool(
    name="execute_python",
    description="Execute Python code in a sandboxed environment. "
                "Use this to perform calculations, data processing, or any Python operations. "
                "Variables and files persist between calls. Use print() to see values.",
)
async def execute_python(context: ExecutionContext, code: str) -> str:
    sandbox = _require_sandbox(context)
    execution = await asyncio.to_thread(sandbox.run_code, code)
    return format_execution(execution)


def format_command_result(result) -> str:
    """Listing 8.24's formatting. Works for CommandResult and CommandExitException (same fields)."""
    parts = []
    if result.stdout:
        parts.append(f"[stdout]\n{result.stdout.rstrip()}")
    if result.stderr:
        parts.append(f"[stderr]\n{result.stderr.rstrip()}")
    parts.append(f"[exit_code] {result.exit_code}")
    return _truncate("\n\n".join(parts))


@tool(name="bash_tool", description="Execute a bash command in a sandboxed environment.")
async def bash_tool(context: ExecutionContext, command: str) -> str:
    """Execute a bash command in the E2B sandbox."""
    sandbox = _require_sandbox(context)
    try:
        result = await asyncio.to_thread(sandbox.commands.run, command)
    except Exception as e:
        if hasattr(e, "exit_code"):  # e2b.CommandExitException: the command ran and failed
            return format_command_result(e)
        raise
    return format_command_result(result)


@tool(name="upload_file", description="Upload a local file to the E2B sandbox environment.")
async def upload_file(context: ExecutionContext, local_path: str, sandbox_path: str | None = None) -> str:
    """Upload a local file to the E2B sandbox."""
    sandbox = _require_sandbox(context)

    if not os.path.exists(local_path):
        return f"Error: Local file not found: {local_path}"
    if not os.path.isfile(local_path):
        return f"Error: Path is not a file: {local_path}"

    if sandbox_path is None:
        sandbox_path = f"/home/user/{os.path.basename(local_path)}"

    try:
        with open(local_path, "rb") as f:
            data = f.read()
        await asyncio.to_thread(sandbox.files.write, sandbox_path, data)
        return f"Successfully uploaded '{local_path}' to '{sandbox_path}'"
    except Exception as e:
        return f"Error uploading file: {e}"
