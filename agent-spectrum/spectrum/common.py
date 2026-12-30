"""Pieces every point shares: the task, the two business tools, the answer key, the result shape.

Why it lives here and not in `workspace/`: the agents can read everything in `workspace/`.
The exchange rates and the answer key must stay out of their reach, or they could
"solve" the task by reading the solution.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT / "workspace"
# The learner's ~/.zshrc may export other keys; the repo's .env must win.
load_dotenv(ROOT.parent / "build-ai-agent-from-scratch" / ".env", override=True)

MODEL = "claude-haiku-5-5"
MAX_STEPS = 15  # hard cap on model calls, for every point where we control the loop

TASK = """\
You are auditing sales orders. The files are in your working directory:
- orders.csv: one row per order
- discount_policy.md: the discount rules

Find every order whose discount violates the policy. Use the get_exchange_rate tool
to convert non-USD amounts; do not guess rates. Do not modify any files.

When you are done, call the submit_answer tool exactly once with the violating order ids
and the sum of their USD values.
"""

# --- the business tools: the "your own tools" part no framework ships ---------------------
# Plain functions with docstrings and type hints. Each point wraps them in its own way
# (@tool, tools=[...], an MCP server); the wrapping is part of what we compare.

# USD per one unit of currency. Fixed fake rates, so the task is deterministic.
RATES = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "JPY": 0.0067}


def get_exchange_rate(currency: str) -> float:
    """Return the official exchange rate: how many USD one unit of `currency` is worth.

    Args:
        currency: ISO currency code, e.g. "EUR".
    """
    code = currency.strip().upper()
    if code not in RATES:
        raise ValueError(f"Unknown currency {currency!r}. Known: {sorted(RATES)}")
    return RATES[code]


def submit_answer(ids: list[int], total_usd: int) -> str:
    """Submit the final audit result. Call this exactly once, at the end.

    Args:
        ids: Order ids whose discount violates the policy.
        total_usd: Sum of the violating orders' values in USD, rounded to an integer.
    """
    # The answer is read from the tool call's arguments (already structured JSON),
    # so this function only has to acknowledge it.
    del ids, total_usd
    return "Answer recorded."


# --- the answer key ------------------------------------------------------------------------

def expected_answer() -> dict:
    """Apply the policy in code: {"ids": [...ascending], "total_usd": int}."""
    ids, total = [], 0.0
    with open(WORKSPACE / "orders.csv") as f:
        for row in csv.DictReader(f):
            usd = float(row["amount"]) * RATES[row["currency"]]
            limit = 20 if usd >= 10_000 else 15
            if float(row["discount_pct"]) > limit:
                ids.append(int(row["order_id"]))
                total += usd
    return {"ids": sorted(ids), "total_usd": round(total)}


def is_correct(answer: dict | None) -> bool:
    """Same ids (order ignored) and a total within 1 USD of the key (rounding slack)."""
    if not answer:
        return False
    key = expected_answer()
    try:
        ids = sorted(int(i) for i in answer["ids"])
        total = float(answer["total_usd"])
    except (KeyError, TypeError, ValueError):
        return False
    return ids == key["ids"] and abs(total - key["total_usd"]) <= 1


@dataclass
class Result:
    """What one run of one point produced. Same shape for every point, so they compare."""
    point: str
    answer: dict | None  # arguments of the last submit_answer call; None if never called
    steps: int  # model calls
    input_tokens: int  # ALL input tokens the model read, cached or not
    output_tokens: int  # including thinking
    tool_calls: list[str] = field(default_factory=list)
    final_text: str = ""
    cached_input_tokens: int = 0  # the part of input_tokens served from the prompt cache (~10x cheaper)

    @property
    def submitted(self) -> bool:
        return self.answer is not None

    @property
    def correct(self) -> bool:
        return is_correct(self.answer)

    def summary(self) -> dict:
        return {
            "point": self.point,
            "submitted": self.submitted,
            "correct": self.correct,
            "answer": self.answer,
            "steps": self.steps,
            "tool_calls": len(self.tool_calls),
            "tools_used": sorted(set(self.tool_calls)),
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
        }


# --- helpers for p1-p3, which all speak LangChain messages -----------------------------------

def result_from_messages(point: str, messages) -> Result:
    """Build a Result from a LangChain message list.

    AIMessages carry `usage_metadata` (tokens) and `tool_calls` (name + parsed args).
    The answer is the args of the last submit_answer call.
    """
    steps = inp = out = cached = 0
    tools: list[str] = []
    answer = None
    final_text = ""
    for m in messages:
        if getattr(m, "type", None) != "ai":
            continue
        steps += 1
        # LangChain's input_tokens already includes cache reads/writes; the details split them.
        u = getattr(m, "usage_metadata", None) or {}
        inp += u.get("input_tokens", 0)
        out += u.get("output_tokens", 0)
        cached += (u.get("input_token_details") or {}).get("cache_read", 0)
        for tc in getattr(m, "tool_calls", None) or []:
            tools.append(tc["name"])
            if tc["name"] == "submit_answer":
                answer = tc["args"]
        final_text = text_of(m) or final_text
    return Result(point, answer, steps, inp, out, tools, final_text, cached)


def text_of(message) -> str:
    """Text of a message whose content may be a string or a list of content blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
