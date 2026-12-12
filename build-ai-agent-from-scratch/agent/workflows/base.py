"""Common base for workflows (Listing 9.4).

The book's workflows subclass Agent so they can go anywhere an Agent goes, but they skip
Agent.__init__, so attributes other code expects are missing. Wrapping a workflow in AgentTool
(needs `.description`) or using it as a sub-agent (needs `.parent`, `.sub_agents`) raised
AttributeError. This base sets those attributes and nothing else: a workflow has no model and
no tools of its own.
"""

from __future__ import annotations

from typing import List

from agent.agent import Agent


class Workflow(Agent):
    """An Agent whose run() orchestrates other agents instead of calling an LLM."""

    def __init__(self, agents: List[Agent], name: str, description: str = ""):
        self.agents = agents
        self.name = name
        self.description = description
        self.instructions = ""
        self.tools = []
        self.sub_agents = []
        self.parent = None
        self.disallow_transfer_to_peers = False
