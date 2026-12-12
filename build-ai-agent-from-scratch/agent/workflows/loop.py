"""Loop workflow (Listing 9.7): repeat a sequence of agents until a stop condition or max_iterations.

The typical use is generate -> critique -> revise. The stop condition is plain code that looks at
the last agent's result (for example "the reviewer said APPROVED"), so the loop always ends:
at worst after max_iterations.
"""

from __future__ import annotations

from typing import Callable, List

from agent.agent import Agent
from agent.context import AgentResult, ExecutionContext
from agent.workflows.base import Workflow

# (last agent's result, iteration number starting at 1) -> stop now?
StopCondition = Callable[[AgentResult, int], bool]


class LoopWorkflow(Workflow):
    """Run agents in a loop until stop condition is met."""

    def __init__(
        self,
        agents: List[Agent],
        stop_condition: StopCondition | None = None,
        max_iterations: int = 10,
        name: str = "loop_workflow",
        description: str = "",
    ):
        super().__init__(agents, name, description)
        self.stop_condition = stop_condition
        self.max_iterations = max_iterations

    async def run(
        self,
        user_input: str | None = None,
        context: ExecutionContext | None = None,
        verbose: bool = False,
        **kwargs,
    ) -> AgentResult:
        """Execute agents in a loop."""
        if context is None:
            context = ExecutionContext()

        result = None
        is_first_agent = True

        for iteration in range(1, self.max_iterations + 1):
            for agent in self.agents:
                context.final_result = None
                context.current_step = 0

                if is_first_agent:  # only the very first run gets the user input
                    result = await agent.run(user_input=user_input, context=context, verbose=verbose)
                    is_first_agent = False
                else:
                    result = await agent.run(context=context, verbose=verbose)
                context = result.context

            if result and self.stop_condition and self.stop_condition(result, iteration):
                break

        return result
