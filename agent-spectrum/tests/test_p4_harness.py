import json
from pathlib import Path

from spectrum.p4_harness import opencode_config, parse_events

from conftest import CORRECT

# Trimmed from a real `opencode run --format json` trial (OpenCode 1.19.6).
EVENTS = [
    {"type": "step_start", "part": {"type": "step-start"}},
    {"type": "tool_use", "part": {"type": "tool", "tool": "read", "state": {"input": {"filePath": "orders.csv"}}}},
    {"type": "step_finish", "part": {"type": "step-finish", "tokens": {"input": 4, "output": 158, "reasoning": 12, "cache": {"write": 12984, "read": 0}}}},
    {"type": "step_start", "part": {"type": "step-start"}},
    {"type": "tool_use", "part": {"type": "tool", "tool": "audit_submit_answer", "state": {"input": CORRECT}}},
    {"type": "step_finish", "part": {"type": "step-finish", "tokens": {"input": 2, "output": 98, "reasoning": 456, "cache": {"write": 312, "read": 13825}}}},
]


def test_parse_events():
    lines = [json.dumps(e) for e in EVENTS] + ["not json, e.g. a stray log line"]
    r = parse_events(lines)
    assert r.steps == 2
    assert r.input_tokens == 4 + 12984 + 0 + 2 + 312 + 13825  # uncached + cache writes + cache reads
    assert r.cached_input_tokens == 13825
    assert r.output_tokens == 158 + 12 + 98 + 456  # output + thinking
    assert r.tool_calls == ["read", "audit_submit_answer"]
    assert r.answer == CORRECT and r.correct


def test_no_submit_means_no_answer():
    r = parse_events([json.dumps(EVENTS[2])])
    assert r.answer is None and not r.submitted


def test_config_denies_edits_shell_web_and_wires_our_mcp_server(tmp_path):
    cfg = opencode_config(tmp_path / "a.json")
    assert cfg["model"].startswith("anthropic/claude-haiku")
    assert all(cfg["permission"][k] == "deny" for k in ("edit", "bash", "webfetch", "external_directory"))
    server = cfg["mcp"]["audit"]
    assert server["command"][-2:] == ["-m", "spectrum.mcp_server"]
    assert Path(server["environment"]["SPECTRUM_ANSWER_FILE"]) == tmp_path / "a.json"
