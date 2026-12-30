"""MCP server exposing our business tools, for p4 (OpenCode).

A finished harness can't import our Python functions, so we serve them over MCP, the
standard tool protocol. The same server would work for any MCP-capable harness.

submit_answer also writes its arguments to $SPECTRUM_ANSWER_FILE, so the p4 runner can
read the structured answer without parsing OpenCode's output.
"""
from __future__ import annotations

import json
import os

from mcp.server.fastmcp import FastMCP

from . import common

mcp = FastMCP("audit")  # OpenCode shows tools as audit_<tool>
mcp.tool()(common.get_exchange_rate)  # register the shared function as-is (defined elsewhere)


@mcp.tool()
def submit_answer(ids: list[int], total_usd: int) -> str:
    """Submit the final audit result. Call this exactly once, at the end.

    Args:
        ids: Order ids whose discount violates the policy.
        total_usd: Sum of the violating orders' values in USD, rounded to an integer.
    """
    path = os.environ.get("SPECTRUM_ANSWER_FILE")
    if path:
        with open(path, "w") as f:
            json.dump({"ids": ids, "total_usd": total_usd}, f)
    return common.submit_answer(ids, total_usd)


if __name__ == "__main__":
    mcp.run()  # stdio transport: OpenCode starts this process and talks over stdin/stdout
