"""Ch05 invariants: chunking, vector search, file tools, callbacks. Embeddings are faked; no network."""

import asyncio
import json
import zipfile

import numpy as np
import pytest

from agent import Agent, ExecutionContext
from agent import callbacks, rag
from agent.tools import list_files, read_file, read_media_file, unzip_file
from agent.types import Event, ToolCall, ToolResult
from conftest import ScriptedLlm, call, say


# --- chunking ------------------------------------------------------------------------------

def test_chunking_covers_text_with_overlap():
    text = "".join(chr(ord("a") + i % 26) for i in range(283))
    chunks = rag.fixed_length_chunking(text, chunk_size=100, overlap=20)
    assert [len(c) for c in chunks] == [100, 100, 100, 43]   # starts at 0, 80, 160, 240
    assert chunks[0][-20:] == chunks[1][:20]                  # neighbours share `overlap` chars
    assert chunks[-1] == text[240:]                          # the end is never lost


def test_chunking_short_text_and_blank_chunks():
    assert rag.fixed_length_chunking("hello", chunk_size=100, overlap=10) == ["hello"]
    assert rag.fixed_length_chunking("   ", chunk_size=2, overlap=0) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (10, 10), (10, -1)])
def test_chunking_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        rag.fixed_length_chunking("abc", chunk_size=size, overlap=overlap)


# --- vector search (fake embeddings) ---------------------------------------------------------

KEYWORDS = ["cat", "dog", "python"]


def fake_embeddings(texts, model=None):
    """One dimension per keyword: similarity = shared keywords. Deterministic, no API."""
    if isinstance(texts, str):
        texts = [texts]
    return np.array([[float(k in t.lower()) for k in KEYWORDS] + [0.01] for t in texts])


@pytest.fixture
def fake_embed(monkeypatch):
    monkeypatch.setattr(rag, "get_embeddings", fake_embeddings)
    monkeypatch.setattr(callbacks, "get_embeddings", fake_embeddings)


def test_vector_search_ranks_by_similarity(fake_embed):
    chunks = ["a dog barks", "python code", "my cat sleeps", "cat and dog"]
    results = rag.vector_search("cat", chunks, fake_embeddings(chunks), top_k=2)
    assert [r["chunk"] for r in results][0] in ("my cat sleeps", "cat and dog")
    assert len(results) == 2 and results[0]["similarity"] >= results[1]["similarity"]
    assert {r["chunk"] for r in results} == {"my cat sleeps", "cat and dog"}


# --- file tools --------------------------------------------------------------------------------

def test_unzip_list_and_read(tmp_path):
    z = tmp_path / "bundle.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("notes.txt", "line one\nline two\nline three\n")
        zf.writestr("sub/data.csv", "a,b\n1,2\n")
    out = unzip_file(str(z))
    assert "Extracted 2 files" in out and (tmp_path / "bundle" / "notes.txt").exists()

    listing = list_files(str(tmp_path / "bundle"))
    assert listing.index("sub/") < listing.index("notes.txt")   # directories first

    assert read_file(str(tmp_path / "bundle" / "notes.txt"), start_line=2, end_line=3) == "   2 | line two\n   3 | line three"
    assert "| a |" in read_file(str(tmp_path / "bundle" / "sub" / "data.csv")).replace("|   a |", "| a |")


def test_list_files_hides_dotfiles_and_reports_bad_paths(tmp_path):
    (tmp_path / ".secret").write_text("x")
    (tmp_path / "f.txt").write_text("x")
    assert ".secret" not in list_files(str(tmp_path))
    assert list_files(str(tmp_path / "missing")).startswith("Path not found")
    assert list_files(str(tmp_path / "f.txt")).startswith("Not a directory")


def test_unzip_many_files_truncates_listing(tmp_path):
    z = tmp_path / "many.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for i in range(25):
            zf.writestr(f"f{i}.txt", "x")
    out = unzip_file(str(z), extract_to=str(tmp_path / "out"))
    assert "... and 5 more files" in out and out.count("  - ") == 20


def test_read_excel(tmp_path):
    import pandas as pd
    path = tmp_path / "t.xlsx"
    pd.DataFrame({"city": ["Paris"], "pop": [2]}).to_excel(path, index=False)
    assert "Paris" in read_file(str(path))


def test_missing_and_unsupported_files_return_messages(tmp_path):
    assert read_file(str(tmp_path / "nope.txt")).startswith("File not found")
    assert unzip_file(str(tmp_path / "nope.zip")).startswith("File not found")
    assert read_media_file(str(tmp_path / "x.docx"), "q") == "Unsupported media format: .docx"


def test_binary_file_raises_so_agent_reports_error(tmp_path):
    p = tmp_path / "blob.bin"
    p.write_bytes(bytes(range(128, 256)))
    with pytest.raises(UnicodeDecodeError):
        read_file(str(p))


# --- agent callbacks -----------------------------------------------------------------------

def add(a: int, b: int) -> int:
    """Add."""
    return a + b


def run(agent):
    return asyncio.run(agent.run("q"))


def tool_results(result):
    return [c for e in result.context.events for c in e.content if isinstance(c, ToolResult)]


def test_before_callback_can_replace_the_tool_call():
    ran = []

    def deny(context, tool_call):
        ran.append(tool_call.name)
        return "denied by policy"

    def spy_add(a: int, b: int) -> int:
        """Add."""
        raise AssertionError("tool must not run")

    agent = Agent(model=ScriptedLlm(call("spy_add", a=1, b=2), say("ok")), tools=[spy_add], before_tool_callbacks=[deny])
    [tr] = tool_results(run(agent))
    assert ran == ["spy_add"] and tr.status == "success" and tr.content == ["denied by policy"]


def test_before_callback_none_lets_tool_run_and_async_callbacks_work():
    async def allow(context, tool_call):
        return None

    agent = Agent(model=ScriptedLlm(call("add", a=1, b=2), say("ok")), tools=[add], before_tool_callbacks=[allow])
    [tr] = tool_results(run(agent))
    assert tr.content == [3]


def test_after_callbacks_chain_in_order():
    def double(context, tr):
        return tr.model_copy(update={"content": [tr.content[0] * 2]})

    async def plus_one(context, tr):
        return tr.model_copy(update={"content": [tr.content[0] + 1]})

    def keep(context, tr):
        return None

    agent = Agent(model=ScriptedLlm(call("add", a=1, b=2), say("ok")), tools=[add], after_tool_callbacks=[double, keep, plus_one])
    [tr] = tool_results(run(agent))
    assert tr.content == [7]   # (1+2)*2+1


def test_unknown_tool_skips_callbacks():
    def boom(context, x):
        raise AssertionError("callbacks must not run for unknown tools")

    agent = Agent(model=ScriptedLlm(call("nope"), say("ok")), tools=[add], before_tool_callbacks=[boom], after_tool_callbacks=[boom])
    [tr] = tool_results(run(agent))
    assert tr.status == "error"


# --- book callbacks ------------------------------------------------------------------------

def test_approval_callback(monkeypatch):
    ctx = ExecutionContext()
    assert callbacks.approval_callback(ctx, ToolCall(tool_call_id="c", name="read_file", arguments={})) is None
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert callbacks.approval_callback(ctx, ToolCall(tool_call_id="c", name="delete_file", arguments={})) is None
    monkeypatch.setattr("builtins.input", lambda _: "n")
    assert "denied" in callbacks.approval_callback(ctx, ToolCall(tool_call_id="c", name="delete_file", arguments={}))


def context_with_search(name, query, call_id="s1"):
    ctx = ExecutionContext()
    ctx.add_event(Event(execution_id=ctx.execution_id, author="agent",
                        content=[ToolCall(tool_call_id=call_id, name=name, arguments={"query": query})]))
    return ctx


@pytest.mark.parametrize("name", ["search_web", "tavily_search", "tavily-search"])
def test_search_compressor_keeps_relevant_chunks(fake_embed, name):
    # Page 3 is long enough for 3 cat-only chunks; everything else is about dogs.
    pages = [{"title": f"t{i}", "content": "cat facts " * 200 if i == 3 else "dog news " * 60} for i in range(6)]
    tr = ToolResult(tool_call_id="s1", name=name, status="success", content=[pages])   # a list, like search_web
    out = callbacks.search_compressor(context_with_search(name, "cat"), tr)

    assert out is not None and out.tool_call_id == "s1"
    compressed = out.content[0]
    assert len(compressed) <= 3 * 500 + 2 * len("\n\n")      # top_k=3 chunks of <= 500 chars
    assert len(compressed) < len(json.dumps(pages))
    assert "cat" in compressed and "dog" not in compressed


def test_search_compressor_passes_through_when_it_should(fake_embed):
    ctx = context_with_search("search_web", "cat")
    short = ToolResult(tool_call_id="s1", name="search_web", status="success", content=["short"])
    other_tool = ToolResult(tool_call_id="s1", name="read_file", status="success", content=["x" * 5000])
    unmatched = ToolResult(tool_call_id="other", name="search_web", status="success", content=["x" * 5000])
    empty = ToolResult(tool_call_id="s1", name="search_web", status="success", content=[])
    assert all(callbacks.search_compressor(ctx, tr) is None for tr in (short, other_tool, unmatched, empty))
