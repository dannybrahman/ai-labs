"""Readable execution traces (Listing 4.34). The trace is the first thing to read when an agent misbehaves."""

from agent.types import Message, ToolCall, ToolResult


def display_trace(context) -> None:
    """Print each event in an ExecutionContext: who wrote it and what it contained."""
    for index, event in enumerate(context.events, start=1):
        print(f"\n[{index}] {event.author}")
        for item in event.content:
            if isinstance(item, Message):
                print(f"  {item.role}: {item.content}")
            elif isinstance(item, ToolCall):
                print(f"  tool call: {item.name}({item.arguments})")
            elif isinstance(item, ToolResult):
                preview = str(item.content[0]) if item.content else ""
                print(f"  tool result: {item.name} [{item.status}] -> {preview[:500]}")
