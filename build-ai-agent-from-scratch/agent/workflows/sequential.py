"""Sequential workflow (Listing 9.5): run agents one after another on one shared context.

Agent 1 gets the user input. Every later agent gets the same context, *no new message*, and
sees everything earlier agents did, ending with the previous agent's answer. Each agent's own
instructions are what make it do something different with that history.
"""

from __future__ import annotations

from typing import List

from agent.agent import Agent
from agent.context import AgentResult, ExecutionContext
from agent.workflows.base import Workflow


class SequentialWorkflow(Workflow):
    """Run agents sequentially, passing context from one to the next."""

    def __init__(self, agents: List[Agent], name: str = "sequential_workflow", description: str = ""):
        super().__init__(agents, name, description)

    async def run(
        self,
        user_input: str | None = None,
        context: ExecutionContext | None = None,
        verbose: bool = False,
        **kwargs,
    ) -> AgentResult:
        """Execute all agents in sequence."""
        if context is None:
            context = ExecutionContext()

        result = None
        for i, agent in enumerate(self.agents):
            # Reset per-agent state: the previous agent's answer would otherwise end the loop
            # immediately, and its step count would eat into this agent's max_steps
            context.final_result = None
            context.current_step = 0

            if i == 0:
                result = await agent.run(user_input=user_input, context=context, verbose=verbose)
            else:
                result = await agent.run(context=context, verbose=verbose)
            context = result.context

        return result
