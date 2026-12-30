"""Ch08 invariants: code execution, sandbox tools, workspace tools, skills. A fake sandbox runs
code in-process (so state persistence is real), and nothing touches E2B or the network."""

import ast
import asyncio
import contextlib
import io
import traceback
from types import SimpleNamespace

import pytest

import main
from agent import Agent, ExecutionContext, ToolConfirmation
from agent.memory import InMemorySessionManager
from agent.skills import discover_skills, generate_skills_prompt, load_skill, parse_frontmatter
from agent.tools import bash_tool, execute_python, tool, upload_file
from agent.tools import code_execution
from agent.tools.code_execution import format_execution
from agent.types import ToolResult
from conftest import ScriptedLlm, call, say


# --- a fake E2B sandbox ----------------------------------------------------------------------

def execution(stdout=(), stderr=(), results=(), error=None):
    return SimpleNamespace(logs=SimpleNamespace(stdout=list(stdout), stderr=list(stderr)),
                           results=list(results), error=error)


def result(text=None, **formats):
    return SimpleNamespace(text=text, **{f: formats.get(f) for f in code_execution.BINARY_FORMATS})


class CommandFailed(Exception):
    """Stands in for e2b.CommandExitException: raised on non-zero exit, carries the output."""
    def __init__(self, stdout, stderr, exit_code):
        super().__init__(f"exit {exit_code}")
        self.stdout, self.stderr, self.exit_code = stdout, stderr, exit_code


class FakeSandbox:
    """Runs code in a persistent namespace, like a Jupyter kernel: stdout, last-expression value, errors."""

    def __init__(self):
        self.ns, self.files_written, self.killed, self.codes = {}, {}, False, []
        self.files = SimpleNamespace(write=lambda path, data: self.files_written.__setitem__(path, data))
        self.commands = SimpleNamespace(run=self._run_command)

    def run_code(self, code):
        self.codes.append(code)
        out = io.StringIO()
        try:
            tree = ast.parse(code)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(out):
                exec(compile(tree, "<cell>", "exec"), self.ns)
                value = eval(compile(ast.Expression(last.value), "<cell>", "eval"), self.ns) if last else None
        except Exception as e:
            err = SimpleNamespace(name=type(e).__name__, value=str(e), traceback=traceback.format_exc())
            return execution(stdout=[out.getvalue()] if out.getvalue() else [], error=err)
        return execution(stdout=[out.getvalue()] if out.getvalue() else [],
                         results=[result(repr(value))] if value is not None else [])

    def _run_command(self, command):
        if command.startswith("fail"):
            raise CommandFailed("", "no such file", 2)
        return SimpleNamespace(stdout=f"ran: {command}\n", stderr="", exit_code=0)

    def kill(self):
        self.killed = True


@pytest.fixture
def sandboxes(monkeypatch):
    """Every sandbox the agent creates, in order."""
    made = []

    def create(timeout=code_execution.SANDBOX_TIMEOUT):
        made.append(FakeSandbox())
        return made[-1]

    monkeypatch.setattr(code_execution, "create_sandbox", create)
    return made


def tool_results(res):
    return [c for e in res.context.events for c in e.content if isinstance(c, ToolResult)]


def run(agent, *args, **kwargs):
    return asyncio.run(agent.run(*args, **kwargs))


# --- formatting --------------------------------------------------------------------------------

def test_format_execution_is_readable_text_not_double_encoded_json():
    text = format_execution(execution(stdout=["hi\n"], results=[result("5")]))
    assert text == "[stdout]\nhi\n\n[result]\n5"
    assert '\\"' not in text


def test_format_execution_hides_binary_outputs():
    big_png = "iVBOR" + "A" * 100_000
    text = format_execution(execution(results=[result("<Figure>", png=big_png)]))
    assert "png output produced" in text and len(text) < 300


def test_format_execution_error_keeps_the_tail_of_the_traceback():
    tb = "\n".join(f"frame {i}" for i in range(30))
    text = format_execution(execution(error=SimpleNamespace(name="ZeroDivisionError", value="division by zero", traceback=tb)))
    assert text.startswith("[error] ZeroDivisionError: division by zero")
    assert "frame 29" in text and "frame 0\n" not in text
    colored = format_execution(execution(error=SimpleNamespace(name="E", value="v", traceback="\x1b[0;31mE\x1b[0m: v")))
    assert "\x1b" not in colored and colored.endswith("E: v")


def test_format_execution_empty_and_truncated():
    assert format_execution(execution()) == "[no output]"
    text = format_execution(execution(stdout=["x" * 50_000]))
    assert len(text) < code_execution.MAX_OUTPUT_CHARS + 100 and "truncated" in text


# --- execute_python in the agent ---------------------------------------------------------------

def test_tool_without_sandbox_is_an_error_result():
    agent = Agent(model=ScriptedLlm(call("execute_python", code="1"), say("ok")), tools=[execute_python])
    [tr] = tool_results(run(agent, "q"))
    assert tr.status == "error" and "No code execution environment" in tr.content[0]


def test_sandbox_lifecycle_and_state_persists_between_calls(sandboxes):
    llm = ScriptedLlm(
        call("execute_python", id="c1", code="data = [1, 2, 3]\nprint('ready')"),
        call("execute_python", id="c2", code="sum(data)"),
        say("6"),
    )
    agent = Agent(model=llm, code_execution="e2b")
    assert [t.name for t in agent.tools] == ["execute_python"]   # added automatically

    res = run(agent, "q")
    first, second = tool_results(res)
    assert first.content == ["[stdout]\nready"] and second.content == ["[result]\n6"]
    assert len(sandboxes) == 1 and sandboxes[0].killed and res.context.code_env is None


def test_sandbox_is_killed_even_when_the_run_crashes(sandboxes):
    class Boom(ScriptedLlm):
        async def generate(self, request):
            raise RuntimeError("network down")

    with pytest.raises(RuntimeError):
        run(Agent(model=Boom(), code_execution="e2b"), "q")
    assert sandboxes[0].killed


def test_concurrent_runs_never_exceed_the_sandbox_limit(monkeypatch, sandboxes):
    monkeypatch.setattr(code_execution, "MAX_CONCURRENT_SANDBOXES", 3)
    monkeypatch.setattr(code_execution, "_slots", {})
    open_now, peak = [0], [0]
    real_create = code_execution.create_sandbox

    def counting_create(timeout=code_execution.SANDBOX_TIMEOUT):
        open_now[0] += 1
        peak[0] = max(peak[0], open_now[0])
        box = real_create(timeout)
        original_kill = box.kill
        box.kill = lambda: (original_kill(), open_now.__setitem__(0, open_now[0] - 1))
        return box

    monkeypatch.setattr(code_execution, "create_sandbox", counting_create)

    class SlowLlm(ScriptedLlm):
        async def generate(self, request):
            await asyncio.sleep(0.01)
            return await super().generate(request)

    async def go():
        agents = [Agent(model=SlowLlm(say("ok")), code_execution="e2b") for _ in range(10)]
        return await asyncio.gather(*(a.run("q") for a in agents))

    results = asyncio.run(go())
    assert all(r.output == "ok" for r in results)
    assert len(sandboxes) == 10 and peak[0] <= 3 and open_now[0] == 0


def test_failed_setup_releases_its_slot(monkeypatch):
    monkeypatch.setattr(code_execution, "MAX_CONCURRENT_SANDBOXES", 1)
    monkeypatch.setattr(code_execution, "_slots", {})

    def refuse(timeout=None):
        raise RuntimeError("429: Rate limit exceeded")

    monkeypatch.setattr(code_execution, "create_sandbox", refuse)

    async def go():
        for _ in range(2):  # with a leaked slot the second run would wait forever
            with pytest.raises(RuntimeError, match="429"):
                await asyncio.wait_for(Agent(model=ScriptedLlm(say("x")), code_execution="e2b").run("q"), 1)

    asyncio.run(go())


def test_callers_sandbox_is_reused_and_not_killed(sandboxes):
    mine = FakeSandbox()
    ctx = ExecutionContext(code_env=mine)
    run(Agent(model=ScriptedLlm(call("execute_python", code="x = 1"), say("ok")), code_execution="e2b"), "q", context=ctx)
    assert sandboxes == [] and not mine.killed and mine.ns["x"] == 1


def test_bad_code_execution_value():
    with pytest.raises(ValueError):
        Agent(model=ScriptedLlm(say("x")), code_execution="docker")


# --- sandbox-executable tools ------------------------------------------------------------------

def test_sandbox_tool_cannot_take_context():
    with pytest.raises(ValueError, match="cannot be sandbox_executable"):
        @tool(sandbox_executable=True)
        def bad(context, x: int) -> int:
            return x


def test_docstringless_tool_does_not_get_the_class_docstring():
    @tool(sandbox_executable=True)
    def no_doc(n: int) -> int:
        return n

    assert no_doc.description == "Function: no_doc"
    assert no_doc.tool_definition["function"]["description"] == "Function: no_doc"


def test_sandbox_tools_need_code_execution_and_all_are_reported():
    @tool(sandbox_executable=True)
    def a() -> int:
        return 1

    @tool(sandbox_executable=True)
    def b() -> int:
        return 2

    with pytest.raises(ValueError, match=r"\['a', 'b'\]"):
        Agent(model=ScriptedLlm(say("x")), tools=[a, b])


def test_get_source_code_strips_multiline_decorator_and_dedents():
    @tool(
        name="double",
        sandbox_executable=True,
    )
    def double(n: int) -> int:
        """Double it."""
        return n * 2

    source = double.get_source_code()
    assert source.startswith("def double(n: int) -> int:")   # dedented, no decorator lines
    ns = {}
    exec(source, ns)
    assert ns["double"](21) == 42
    with pytest.raises(ValueError):
        execute_python.get_source_code()                       # not sandbox_executable


def test_sandbox_tools_are_registered_and_callable_from_code(sandboxes):
    @tool(sandbox_executable=True)
    def fetch_numbers(n: int) -> list:
        """Return 0..n-1 (imagine a large API response)."""
        return list(range(n))

    llm = ScriptedLlm(call("execute_python", code="len(fetch_numbers(1000))"), say("1000"))
    agent = Agent(model=llm, tools=[fetch_numbers], code_execution="e2b")
    res = run(agent, "q")

    assert sandboxes[0].codes[0].startswith("def fetch_numbers")       # registered first
    [tr] = tool_results(res)
    assert tr.content == ["[result]\n1000"]                            # only the count reaches the context
    instructions = "\n".join(llm.requests[0].instructions)
    assert "## Sandbox-Executable Tools" in instructions and '"fetch_numbers"' in instructions
    assert [t.name for t in agent.tools] == ["fetch_numbers", "execute_python"]   # also directly callable


def test_failed_registration_kills_the_sandbox(sandboxes):
    @tool(sandbox_executable=True)
    def broken() -> int:
        return undefined_name  # noqa: F821  (fine to define, but we make registration fail below)

    broken.get_source_code = lambda: "raise ImportError('no module')"
    with pytest.raises(RuntimeError, match="Failed to set up code execution environment"):
        run(Agent(model=ScriptedLlm(say("x")), tools=[broken], code_execution="e2b"), "q")
    assert sandboxes[0].killed


# --- workspace tools ---------------------------------------------------------------------------

def ctx_with_sandbox():
    return ExecutionContext(code_env=FakeSandbox())


def test_bash_tool_success_and_nonzero_exit():
    ctx = ctx_with_sandbox()
    assert asyncio.run(bash_tool.execute(ctx, command="ls")) == "[stdout]\nran: ls\n\n[exit_code] 0"
    failed = asyncio.run(bash_tool.execute(ctx, command="fail now"))
    assert failed == "[stderr]\nno such file\n\n[exit_code] 2"   # a result the model can read, not a crash


def test_upload_file(tmp_path):
    ctx = ctx_with_sandbox()
    f = tmp_path / "sales.xlsx"
    f.write_bytes(b"PK\x03\x04data")
    out = asyncio.run(upload_file.execute(ctx, local_path=str(f)))
    assert out == f"Successfully uploaded '{f}' to '/home/user/sales.xlsx'"
    assert ctx.code_env.files_written["/home/user/sales.xlsx"] == b"PK\x03\x04data"
    assert asyncio.run(upload_file.execute(ctx, local_path=str(tmp_path / "no.txt"))).startswith("Error: Local file not found")
    assert asyncio.run(upload_file.execute(ctx, local_path=str(tmp_path))).startswith("Error: Path is not a file")


def test_upload_file_schema_hides_context_and_optional_path():
    params = upload_file.tool_definition["function"]["parameters"]
    assert set(params["properties"]) == {"local_path", "sandbox_path"} and params["required"] == ["local_path"]


# --- skills ------------------------------------------------------------------------------------

def make_skill(root, folder, frontmatter, body="Do the thing.", extra=None):
    d = root / folder
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\n{frontmatter}\n---\n\n{body}\n")
    for name, text in (extra or {}).items():
        (d / name).write_text(text)
    return d


def test_parse_frontmatter():
    assert parse_frontmatter('---\nname: pdf-merge\ndescription: "Merge: PDFs"\n---\nbody') == \
        {"name": "pdf-merge", "description": "Merge: PDFs"}        # only the first ':' splits
    assert parse_frontmatter("no frontmatter") == {}


def test_discover_skills_skips_invalid_and_hidden(tmp_path):
    make_skill(tmp_path, "pdf-merge", "name: pdf-merge\ndescription: Merge PDFs.")
    make_skill(tmp_path, "csv-clean", "name: csv-clean\ndescription: Clean CSVs.")
    make_skill(tmp_path, "nameless", "description: no name")
    make_skill(tmp_path, ".hidden", "name: hidden\ndescription: x")
    (tmp_path / "empty").mkdir()
    assert [s.name for s in discover_skills(tmp_path)] == ["csv-clean", "pdf-merge"]
    assert discover_skills(tmp_path / "missing") == []
    assert load_skill(tmp_path / "empty") is None


def test_skills_prompt_has_descriptions_but_not_bodies(tmp_path):
    make_skill(tmp_path, "pdf-merge", "name: pdf-merge\ndescription: Merge PDFs.", body="SECRET_BODY_TEXT")
    prompt = generate_skills_prompt(discover_skills(tmp_path))
    assert "Merge PDFs." in prompt and "/home/user/skills/pdf-merge/SKILL.md" in prompt
    assert "SECRET_BODY_TEXT" not in prompt                          # progressive disclosure
    assert generate_skills_prompt([]) == ""


def test_agent_uploads_skills_and_adds_prompt(tmp_path, sandboxes):
    make_skill(tmp_path, "pdf-merge", "name: pdf-merge\ndescription: Merge PDFs.", extra={"merge.py": "print(1)"})
    llm = ScriptedLlm(say("ok"))
    run(Agent(model=llm, code_execution="e2b", skills_path=str(tmp_path)), "q")
    assert set(sandboxes[0].files_written) == {"/home/user/skills/pdf-merge/SKILL.md",
                                               "/home/user/skills/pdf-merge/merge.py"}
    assert "## Available Skills" in "\n".join(llm.requests[0].instructions)


def test_skills_need_code_execution(tmp_path):
    with pytest.raises(ValueError, match="skills_path needs code_execution"):
        Agent(model=ScriptedLlm(say("x")), skills_path=str(tmp_path))


# --- interaction with ch06 pause/resume --------------------------------------------------------

def test_resumed_confirmation_has_a_sandbox(sandboxes):
    @tool(requires_confirmation=True)
    def run_in_sandbox(context, code: str) -> str:
        """Run code after approval."""
        return format_execution(context.code_env.run_code(code))

    sm = InMemorySessionManager()
    llm = ScriptedLlm(call("run_in_sandbox", id="c1", code="2 + 2"), say("4"))
    agent = Agent(model=llm, tools=[run_in_sandbox], code_execution="e2b", session_manager=sm)

    paused = run(agent, "q", session_id="s")
    assert paused.status == "pending_confirmation" and sandboxes[0].killed   # pausing ends the run

    done = run(agent, session_id="s", tool_confirmations=[ToolConfirmation(tool_call_id="c1", approved=True)])
    [tr] = tool_results(done)
    assert tr.status == "success" and tr.content == ["[result]\n4"]           # a fresh sandbox was ready
    assert len(sandboxes) == 2 and sandboxes[1].killed


# --- main.py -----------------------------------------------------------------------------------

def names(tools):
    return [getattr(t, "name", None) or t.__name__ for t in tools]


def test_code_flag_adds_workspace_tools():
    assert names(asyncio.run(main.build_tools("search", code=True)))[-2:] == ["upload_file", "bash_tool"]


def test_code_flag_needs_an_agent(capsys):
    with pytest.raises(SystemExit):
        main.main(["eval", "--tools", "none", "--code"])
    assert "need an agent" in capsys.readouterr().err
