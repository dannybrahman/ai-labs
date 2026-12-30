"""Point 4: FINISHED HARNESS (OpenCode). We only configure it.

No Python agent code at all. We write:
- a config file: model, our MCP server, permissions (no edits, no shell, no web)
- the MCP server that exposes our business tools (spectrum/mcp_server.py)
OpenCode brings the loop, its system prompt, file tools, model calls and prompt caching.

Process chain: this runner -> `opencode` (separate program) -> mcp_server.py (OpenCode
starts it from the config). Our Python never calls the model here.

Each run gets a fresh temporary copy of the workspace *outside* this git repo, so
OpenCode can't load the repo's CLAUDE.md/AGENTS.md files as extra context and can't
touch the real data.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .common import MODEL, ROOT, TASK, WORKSPACE, Result


def opencode_config(answer_file: Path) -> dict:
    """OpenCode 1.x ("V1") config. The V2 docs use a different shape; 1.19 rejects it."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": f"anthropic/{MODEL}",
        "mcp": {
            "audit": {  # tools appear to the model as audit_get_exchange_rate, audit_submit_answer
                "type": "local",
                "enabled": True,
                "command": [sys.executable, "-m", "spectrum.mcp_server"],
                "environment": {"PYTHONPATH": str(ROOT), "SPECTRUM_ANSWER_FILE": str(answer_file)},
            }
        },
        # Same capabilities as p1-p3: read files + our tools. No edits, shell, or web.
        "permission": {"edit": "deny", "bash": "deny", "webfetch": "deny", "external_directory": "deny"},
    }


def parse_events(lines: list[str]) -> Result:
    """Turn `opencode run --format json` events (one JSON object per line) into a Result.

    step_finish = one model call, with token counts. tool_use = one tool call, with its input.
    Anthropic reports uncached input, cache writes and cache reads separately; we sum them
    so input_tokens means "everything the model read", as for p1-p3.
    """
    steps = inp = out = cached = 0
    tools: list[str] = []
    answer = None
    text = ""
    for line in lines:
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        part = e.get("part", {})
        if e.get("type") == "step_finish":
            t = part.get("tokens", {})
            cache = t.get("cache", {})
            steps += 1
            inp += t.get("input", 0) + cache.get("write", 0) + cache.get("read", 0)
            cached += cache.get("read", 0)
            out += t.get("output", 0) + t.get("reasoning", 0)
        elif e.get("type") == "tool_use":
            name = part.get("tool", "")
            tools.append(name)
            if name.endswith("submit_answer"):
                answer = part.get("state", {}).get("input")
        elif e.get("type") == "text":
            text = part.get("text", "") or text
    return Result("p4_harness", answer, steps, inp, out, tools, text, cached)


STOP_REQUEST = "\nAfter calling submit_answer, stop immediately. Do not write any further message.\n"


def run(task: str = TASK, stop_on_submit: bool = False, timeout: int = 300) -> Result:
    """stop_on_submit (experiment 6): OpenCode's loop isn't ours and has no such option,
    so the only lever left is to *ask* the model in the prompt and hope it complies."""
    if stop_on_submit:
        task += STOP_REQUEST
    tmp = Path(tempfile.mkdtemp(prefix="spectrum-oc-"))
    try:
        work = tmp / "work"
        shutil.copytree(WORKSPACE, work)
        answer_file = tmp / "answer.json"
        (work / "opencode.json").write_text(json.dumps(opencode_config(answer_file), indent=2))
        proc = subprocess.run(
            ["opencode", "run", "--dir", str(work), "--format", "json", "--auto", task],
            stdin=subprocess.DEVNULL,  # without this, `opencode run` waits forever for stdin
            capture_output=True, text=True, timeout=timeout,
            env=os.environ.copy(),  # carries ANTHROPIC_API_KEY loaded from .env by common
        )
        if proc.returncode != 0:
            raise RuntimeError(f"opencode exited {proc.returncode}: {proc.stderr[-2000:]}")
        result = parse_events(proc.stdout.splitlines())
        # Cross-check: the answer our MCP server actually received should match the event.
        if answer_file.exists() and result.answer != json.loads(answer_file.read_text()):
            raise RuntimeError("submit_answer event and MCP server disagree")
        return result
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    print(run().summary())
