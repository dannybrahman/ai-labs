"""Shared test helpers. Tests never call a real API: a scripted fake model plays the LLM."""
import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage


class ScriptedModel(FakeMessagesListChatModel):
    """Returns canned AIMessages in order. bind_tools records the menu and returns self,
    so the same object works where code expects a tool-bound model."""

    offered_tools: list = []

    def bind_tools(self, tools, **kwargs):
        self.offered_tools = [getattr(t, "name", None) or t.get("name") for t in tools]
        return self


def call(name, args, id):
    return {"name": name, "args": args, "id": id}


def ai(*tool_calls, text=""):
    return AIMessage(text, tool_calls=list(tool_calls))


CORRECT = {"ids": [1003, 1005, 1007, 1010, 1012], "total_usd": 50705}

# A typical good run: read, convert, submit, then a closing message.
SCRIPT = [
    ai(call("read_file", {"name": "orders.csv"}, "c1"), call("read_file", {"name": "discount_policy.md"}, "c2")),
    ai(call("get_exchange_rate", {"currency": "EUR"}, "c3")),
    ai(call("submit_answer", CORRECT, "c4")),
    ai(text="Done: 5 violating orders."),
]


@pytest.fixture
def scripted():
    return lambda responses=SCRIPT: ScriptedModel(responses=list(responses))
