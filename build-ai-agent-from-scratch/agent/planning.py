"""Planning and reflection tools (Ch 7, Listings 7.1, 7.2, 7.4).

Neither tool *does* anything in the world. They are reasoning made visible:

- `create_tasks` makes the model write a plan as a tool call. The rendered checklist comes back as the
  tool result, so the plan sits in the context, and every later step sees it until the model rewrites it.
- `reflection` gives the model a sanctioned place to stop and assess (progress, a failed tool,
  conflicting sources, a final self-check). The tool just echoes the analysis back.

The docstrings are the real implementation: they become the tool descriptions, and their
WHEN TO USE / WHEN NOT TO USE sections are what decide how often the model calls these tools.
Same as the book's `scratch_agents/planning.py`.
"""

from typing import List, Literal

from pydantic import BaseModel

from agent.tools.base import tool


class Task(BaseModel):
    """A task in the agent's plan."""
    content: str
    status: Literal["pending", "in_progress", "completed"]

    def __str__(self):
        if self.status == "pending":
            return f"[ ] {self.content}"
        elif self.status == "in_progress":
            return f"[>] **{self.content}**"
        elif self.status == "completed":
            return f"[x] ~~{self.content}~~"
        return self.content


@tool
def create_tasks(tasks: List[Task]) -> str:
    """Create or update a task plan.

    WHEN TO USE:
    - Complex queries requiring multiple steps of research
    - Questions that need to combine information from different sources

    WHEN NOT TO USE:
    - Simple questions answerable with a single search
    - Tasks with obvious, straightforward procedures

    HOW TO USE:
    - Regenerate the entire task list with updated statuses
    - Mark completed tasks as 'completed'
    - Mark the next task to work on as 'in_progress'
    - Keep future tasks as 'pending'
    """
    # The LLM's arguments arrive as plain dicts (parsed JSON), so validate each one into a Task.
    # A bad status raises a ValidationError, which the agent turns into an error ToolResult.
    result = []
    for task in tasks:
        result.append(str(Task.model_validate(task)))
    return "\n".join(result)


@tool
def reflection(analysis: str, need_replan: bool = False) -> str:
    """Pause and analyze progress before continuing.

    WHEN TO USE:
    1. PROGRESS REVIEW - After completing a meaningful step
       "Kipchoge's record found: 2:01:09. Moving to moon distance research."

    2. ERROR ANALYSIS - When a tool fails or returns unexpected results
       "Wikipedia tool failed. Cause: service unavailable. Alternative: use web search."

    3. RESULT SYNTHESIS - When combining information from multiple sources
       "Two different moon distances found. Problem asks for closest approach, so using perigee: 356,500km."

    4. SELF CHECK - Before providing final answer
       "Have all required data: marathon pace 20.81km/h, moon distance 356,500km. Ready to calculate."

    WHEN NOT TO USE:
    - After every single tool call (excessive overhead)
    - During simple, straightforward operations
    - When everything is proceeding as expected

    Args:
        analysis: Your assessment of current situation and next direction
        need_replan: Set True if the current plan needs modification
    """
    if need_replan:
        return f"Reflection recorded (REPLAN NEEDED): {analysis}"
    return f"Reflection recorded: {analysis}"
