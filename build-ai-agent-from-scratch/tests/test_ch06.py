"""Ch06 invariants: sessions, before-LLM callbacks, pause/resume, context optimization, long-term memory.
Fake LLMs and a fake embedding function; no network."""

import asyncio
import uuid
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent import Agent, ExecutionContext, ToolConfirmation
from agent.llm import LlmClient, LlmRequest, LlmResponse, build_messages
from agent.memory import (
    ContextOptimizer,
    InMemorySessionManager,
    TaskMemory,
    TaskMemoryManager,
    apply_compaction,
    apply_sliding_window,
    apply_summarization,
    count_tokens,
)
from agent.memory.context_optimizer import _safe_cut
from agent.tools import tool
from agent.tools.memory_tool import MemoryTool
from agent.types import Message, ToolCall, ToolResult
from conftest import ScriptedLlm, call, say


def run(coro):
    return asyncio.run(coro)


def assert_api_valid(messages):
    """Every tool message must answer a tool call from the closest preceding assistant message,
    and every tool call must be answered before the next non-tool message."""
    open_calls = set()
    for m in messages:
        if m["role"] == "tool":
            assert m["tool_call_id"] in open_calls, f"orphan tool result {m['tool_call_id']}"
            open_calls.discard(m["tool_call_id"])
        else:
            assert not open_calls, f"unanswered tool calls {open_calls}"
            if m["role"] == "assistant" and m.get("tool_calls"):
                open_calls = {c["id"] for c in m["tool_calls"]}
    assert not open_calls, f"unanswered tool calls {open_calls}"


def last_request_messages(llm):
    return build_messages(llm.requests[-1])


def add(a: int, b: int) -> int:
    """Add."""
    return a + b


# --- sessions ---------------------------------------------------------------------------------------

def test_session_carries_history_between_runs():
    llm = ScriptedLlm(say("Nice to meet you, Ada."), say("Your name is Ada."))
    sessions = InMemorySessionManager()
    agent = Agent(model=llm, session_manager=sessions)

    run(agent.run("My name is Ada.", session_id="s1"))
    second = run(agent.run("What is my name?", session_id="s1"))

    assert [m["content"] for m in last_request_messages(llm)] == [
        "My name is Ada.", "Nice to meet you, Ada.", "What is my name?",
    ]
    assert second.output == "Your name is Ada."
    assert len(run(sessions.get("s1")).events) == 4


def test_sessions_are_isolated_and_steps_reset_per_run():
    llm = ScriptedLlm(say("ok"))
    agent = Agent(model=llm, session_manager=InMemorySessionManager(), max_steps=1)
    run(agent.run("a", session_id="s1"))
    r = run(agent.run("b", session_id="s2"))
    assert [m["content"] for m in last_request_messages(llm)] == ["b"]
    assert r.context.current_step == 1 and r.output == "ok"   # max_steps=1 still allows one step per run


def test_session_manager_rejects_duplicate_create():
    sm = InMemorySessionManager()
    run(sm.create("x"))
    with pytest.raises(ValueError):
        run(sm.create("x"))
    assert run(sm.get_or_create("x")).session_id == "x"


def test_without_session_id_nothing_is_stored():
    sm = InMemorySessionManager()
    run(Agent(model=ScriptedLlm(say("ok")), session_manager=sm).run("hi"))
    assert sm._sessions == {}


# --- before_llm callbacks ---------------------------------------------------------------------------

def test_before_llm_callback_can_edit_request():
    llm = ScriptedLlm(say("ok"))

    def add_rule(context, request):
        request.append_instructions("Answer in French.")

    run(Agent(model=llm, instructions="Be brief.", before_llm_callbacks=[add_rule]).run("hi"))
    assert llm.requests[0].instructions == ["Be brief.", "Answer in French."]


def test_before_llm_callback_can_skip_the_llm():
    llm = ScriptedLlm(say("from the LLM"))

    async def cached(context, request):
        return LlmResponse(content=[Message(role="assistant", content="from the cache")])

    r = run(Agent(model=llm, before_llm_callbacks=[cached]).run("hi"))
    assert r.output == "from the cache" and llm.requests == []


def test_request_carries_model_id():
    llm = ScriptedLlm(say("ok"))
    llm.model = "gpt-test"
    run(Agent(model=llm).run("hi"))
    assert llm.requests[0].model_id == "gpt-test"


# --- pause and resume -------------------------------------------------------------------------------

deleted = []


@tool(requires_confirmation=True, confirmation_message="Delete {arguments[filename]}?")
def delete_file(filename: str, force: bool = False) -> str:
    """Delete a file."""
    deleted.append((filename, force))
    return f"deleted {filename}"


@pytest.fixture
def confirm_agent():
    deleted.clear()
    llm = ScriptedLlm(
        LlmResponse(content=[
            ToolCall(tool_call_id="d1", name="delete_file", arguments={"filename": "a.txt"}),
            ToolCall(tool_call_id="x1", name="add", arguments={"a": 1, "b": 2}),
        ]),
        say("done"),
    )
    return Agent(model=llm, tools=[delete_file, add], session_manager=InMemorySessionManager()), llm


def test_confirmation_pauses_without_running_the_tool(confirm_agent):
    agent, llm = confirm_agent
    r = run(agent.run("delete a.txt", session_id="s"))
    assert r.status == "pending_confirmation" and deleted == []
    [p] = r.pending_tool_calls
    assert p.tool_call.name == "delete_file" and p.confirmation_message == "Delete a.txt?"
    # The tool that needs no approval already ran; its result is recorded
    results = [c for e in r.context.events for c in e.content if isinstance(c, ToolResult)]
    assert [(t.tool_call_id, t.content) for t in results] == [("x1", [3])]
    assert run(agent.session_manager.get("s")).state["pending_tool_calls"]


def test_approve_with_modified_arguments_merges_and_resumes(confirm_agent):
    agent, llm = confirm_agent
    run(agent.run("delete a.txt", session_id="s"))
    r = run(agent.run(session_id="s", tool_confirmations=[
        ToolConfirmation(tool_call_id="d1", approved=True, modified_arguments={"force": True}),
    ]))
    assert r.status == "complete" and r.output == "done"
    assert deleted == [("a.txt", True)]                # original filename kept, force overridden
    assert_api_valid(last_request_messages(llm))
    assert "pending_tool_calls" not in r.context.state


def test_reject_with_reason_reaches_the_llm(confirm_agent):
    agent, llm = confirm_agent
    run(agent.run("delete a.txt", session_id="s"))
    run(agent.run(session_id="s", tool_confirmations=[
        ToolConfirmation(tool_call_id="d1", approved=False, reason="That file is important."),
    ]))
    assert deleted == []
    msgs = last_request_messages(llm)
    assert_api_valid(msgs)
    assert any(m["role"] == "tool" and m["content"] == "That file is important." for m in msgs)


@pytest.mark.parametrize("resume", ["new message", "unmatched id"])
def test_every_pending_call_gets_a_result(confirm_agent, resume):
    agent, llm = confirm_agent
    run(agent.run("delete a.txt", session_id="s"))
    if resume == "new message":
        run(agent.run("actually, never mind", session_id="s"))
    else:
        run(agent.run(session_id="s", tool_confirmations=[ToolConfirmation(tool_call_id="other", approved=True)]))
    msgs = last_request_messages(llm)
    assert_api_valid(msgs)
    assert deleted == []
    assert any(m["role"] == "tool" and "not approved" in m["content"] for m in msgs)


# --- context optimization ---------------------------------------------------------------------------

def tc(i, name="search_web", **args):
    return ToolCall(tool_call_id=f"c{i}", name=name, arguments=args or {"query": f"q{i}"})


def tr(i, name="search_web", text="x" * 50):
    return ToolResult(tool_call_id=f"c{i}", name=name, status="success", content=[text])


def history():
    """user, then 6 tool batches (some with 2 parallel calls), with assistant text in between."""
    items = [Message(role="user", content="question")]
    n = 0
    for b in range(6):
        if b % 2:
            items += [tc(n), tc(n + 1), tr(n), tr(n + 1)]
            n += 2
        else:
            items += [Message(role="assistant", content=f"thinking {b}"), tc(n), tr(n)]
            n += 1
    return items


def request_with(contents):
    return LlmRequest(instructions=["sys"], contents=list(contents))


@pytest.mark.parametrize("window", range(1, 20))
def test_sliding_window_never_orphans_tool_results(window):
    req = request_with(history())
    apply_sliding_window(ExecutionContext(), req, window_size=window)
    assert req.contents[0] == Message(role="user", content="question")
    # keeping a batch whole may add up to (largest batch - 1) = 3 items beyond the window
    assert len(req.contents) - 1 <= window + 3
    assert_api_valid(build_messages(req))


def test_safe_cut_backs_up_to_the_start_of_a_batch():
    items = [Message(role="user", content="q"), tc(0), tc(1), tr(0), tr(1), Message(role="assistant", content="a")]
    assert [_safe_cut(items, i) for i in range(len(items))] == [0, 1, 1, 1, 1, 5]


def test_compaction_replaces_bulky_results_with_pointers():
    contents = [Message(role="user", content="q"), tc(0, query="nobel 2025"), tr(0, text="huge" * 1000),
                tc(1, name="read_file", file_path="/tmp/a.txt"), tr(1, name="read_file", text="body" * 1000),
                tc(2, name="add", a=1, b=2), tr(2, name="add", text="3")]
    req = request_with(contents)
    apply_compaction(ExecutionContext(), req)
    texts = [c.content[0] for c in req.contents if isinstance(c, ToolResult)]
    assert texts == [
        "Search results processed. Query: nobel 2025. Re-search if needed.",
        "File content from /tmp/a.txt. Re-read if needed.",
        "3",                                                  # tools without a rule are untouched
    ]
    assert_api_valid(build_messages(req))


class SummaryLlm:
    def __init__(self):
        self.calls = 0

    async def generate(self, request):
        self.calls += 1
        return LlmResponse(content=[Message(role="assistant", content="SUMMARY")])


@pytest.mark.parametrize("keep_recent", range(1, 12))
def test_summarization_moves_old_items_into_instructions(keep_recent):
    req = request_with(history())
    llm = SummaryLlm()
    run(apply_summarization(ExecutionContext(), req, llm, keep_recent=keep_recent))
    assert llm.calls == 1
    assert req.instructions == ["sys", "[Previous work summary]\nSUMMARY"]
    assert req.contents[0].role == "user" and len(req.contents) < len(history())
    assert_api_valid(build_messages(req))


def test_count_tokens_grows_with_content_and_tools():
    small = request_with([Message(role="user", content="hi")])
    big = request_with([Message(role="user", content="hi " * 500)])
    assert count_tokens(big) > count_tokens(small) > 0
    from agent.tools import FunctionTool
    with_tool = request_with([Message(role="user", content="hi")])
    with_tool.tools = [FunctionTool(add)]
    assert count_tokens(with_tool) > count_tokens(small)


def test_optimizer_does_the_cheapest_thing_that_fits():
    contents = [Message(role="user", content="q"), tc(0), tr(0, text="word " * 3000), Message(role="assistant", content="ok")]

    below = request_with(contents)
    llm = SummaryLlm()
    run(ContextOptimizer(llm, token_threshold=10**6)(ExecutionContext(), below))
    assert below.contents == contents and llm.calls == 0          # under budget: untouched

    compact_enough = request_with(contents)
    run(ContextOptimizer(llm, token_threshold=1000)(ExecutionContext(), compact_enough))
    assert "Re-search" in compact_enough.contents[2].content[0] and llm.calls == 0

    still_too_big = request_with(contents)
    run(ContextOptimizer(llm, token_threshold=1, keep_recent=1)(ExecutionContext(), still_too_big))
    assert llm.calls == 1                                         # only then pay for a summary


def test_optimizer_as_callback_keeps_the_agent_valid():
    big = "word " * 3000
    llm = ScriptedLlm(call("search_web", "c1", query="a"), call("search_web", "c2", query="b"), say("done"))

    def search_web(query: str) -> str:
        """Search."""
        return big

    agent = Agent(model=llm, tools=[search_web], before_llm_callbacks=[ContextOptimizer(SummaryLlm(), token_threshold=500)])
    r = run(agent.run("q"))
    assert r.output == "done"
    for req in llm.requests:
        assert_api_valid(build_messages(req))
    assert all(len(str(c.content[0])) < 200 for c in llm.requests[-1].contents if isinstance(c, ToolResult))
    # the stored history is untouched: optimization only changes what is sent
    stored = [c for e in r.context.events for c in e.content if isinstance(c, ToolResult)]
    assert [c.content[0] for c in stored] == [big, big]


# --- LlmClient.ask ----------------------------------------------------------------------------------

def test_ask_parses_fenced_json_and_raises_on_errors(monkeypatch):
    from agent import llm as llm_mod

    replies = iter(['```json\n{"decision": "SKIP", "reason": "same"}\n```', RuntimeError("down")])

    async def fake(**kw):
        r = next(replies)
        if isinstance(r, Exception):
            raise r
        msg = NS(content=r, tool_calls=None)
        return NS(choices=[NS(message=msg)], usage=NS(prompt_tokens=1, completion_tokens=1))

    monkeypatch.setattr(llm_mod, "acompletion", fake)
    from agent.memory.long_term import DuplicateCheckResult
    out = run(LlmClient("m").ask("check", response_format=DuplicateCheckResult))
    assert out == DuplicateCheckResult(decision="SKIP", reason="same")
    with pytest.raises(RuntimeError, match="down"):
        run(LlmClient("m").ask("again"))


# --- long-term memory ---------------------------------------------------------------------------------

from chromadb.api.types import EmbeddingFunction


class KeywordEmbedding(EmbeddingFunction):
    """Deterministic fake: one dimension per keyword."""
    KEYWORDS = ["marathon", "moon", "spreadsheet", "python"]

    def __init__(self):
        pass

    def __call__(self, input):
        return [np.array([float(k in t.lower()) for k in self.KEYWORDS] + [0.1], dtype=np.float32) for t in input]

    @staticmethod
    def name():
        return "keyword-fake"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return KeywordEmbedding()


class MemoryLlm:
    """Fake for TaskMemoryManager: ask() returns queued objects (or raises them)."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    async def ask(self, prompt, response_format=None):
        self.prompts.append(prompt)
        a = self.answers.pop(0)
        if isinstance(a, Exception):
            raise a
        return a


def manager(*answers):
    return TaskMemoryManager(MemoryLlm(*answers), collection_name=f"t_{uuid.uuid4().hex}", embedding_function=KeywordEmbedding())


MARATHON = TaskMemory(task_summary="Kipchoge marathon pace to the moon", approach="search + calculator",
                      final_answer="17", is_correct=False, error_analysis="wrong distance")


def ctx_with_history():
    ctx = ExecutionContext()
    from agent.types import Event
    ctx.add_event(Event(execution_id=ctx.execution_id, author="user", content=[Message(role="user", content="marathon moon?")]))
    return ctx


def test_save_then_search_round_trip():
    from agent.memory.long_term import DuplicateCheckResult
    m = manager(MARATHON)
    memory_id = run(m.save(ctx_with_history()))
    assert memory_id
    [found] = run(m.search("How long to run to the moon at marathon pace?", top_k=3))
    assert found.task_summary == MARATHON.task_summary and found.is_correct is False
    assert "marathon moon?" in m.llm_client.prompts[0]            # extraction saw the history


def test_duplicate_is_skipped_and_none_fields_survive():
    from agent.memory.long_term import DuplicateCheckResult
    no_analysis = MARATHON.model_copy(update={"error_analysis": None, "is_correct": True})
    m = manager(no_analysis, no_analysis, DuplicateCheckResult(decision="SKIP", reason="same"))
    assert run(m.save(ctx_with_history()))
    assert run(m.save(ctx_with_history())) is None                # second one judged a duplicate
    assert m.collection.count() == 1
    [found] = run(m.search("marathon"))
    assert found.error_analysis == ""                             # Chroma can't store None


def test_extraction_failure_saves_nothing():
    m = manager(ValueError("bad json"))
    assert run(m.save(ctx_with_history())) is None and m.collection.count() == 0


def test_memory_tool_is_hidden_and_injects_past_experiences():
    m = manager(MARATHON)
    run(m.save(ctx_with_history()))
    llm = ScriptedLlm(say("ok"))
    agent = Agent(model=llm, tools=[add], memory_manager=m)
    m.llm_client.answers = [ValueError("skip saving this run")]    # end-of-run save fails quietly

    r = run(agent.run("At marathon pace, how long to the moon?"))
    assert r.output == "ok"
    req = llm.requests[0]
    assert [t.name for t in req.tools] == ["add"]                  # recall_memory is not offered to the LLM
    assert any(isinstance(t, MemoryTool) for t in agent.tools)
    assert "<PAST_EXPERIENCES>" in req.instructions[-1] and "wrong distance" in req.instructions[-1]


def test_agent_saves_a_memory_after_each_run():
    m = manager(MARATHON)
    run(Agent(model=ScriptedLlm(say("17")), memory_manager=m).run("marathon to the moon?"))
    assert m.collection.count() == 1
