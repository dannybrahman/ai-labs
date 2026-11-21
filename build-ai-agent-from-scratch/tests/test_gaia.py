"""Invariant tests for agent.eval.gaia. No network: `acompletion` is replaced by a fake."""

import asyncio
from types import SimpleNamespace

import pytest

from agent.eval import gaia
from agent.eval.gaia import GaiaOutput, get_provider, is_correct


def fake_response(content, finish_reason="stop"):
    """Shape-compatible stand-in for a LiteLLM ModelResponse."""
    msg = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason=finish_reason)])


@pytest.fixture
def fake_llm(monkeypatch):
    """Patch acompletion; `calls` records kwargs, `reply` decides the response per call."""
    calls = []
    state = {"reply": lambda kw: fake_response('{"is_solvable": true, "final_answer": "Paris"}')}

    async def fake_acompletion(**kw):
        calls.append(kw)
        r = state["reply"](kw)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(gaia, "acompletion", fake_acompletion)
    return SimpleNamespace(calls=calls, state=state)


PROBLEM = {"task_id": "t1", "Question": "Capital of France?", "Final answer": "Paris"}


# --- pure helpers -------------------------------------------------------------

@pytest.mark.parametrize("pred,ans,ok", [
    ("Paris", "Paris", True),
    ("  paris ", "PARIS", True),   # trim + case-insensitive
    ("Paris.", "Paris", False),    # punctuation matters: exact match
    ("1,000", "1000", False),      # formatting matters
    ("", "Paris", False),
    (None, "Paris", False),
])
def test_is_correct(pred, ans, ok):
    assert is_correct(pred, ans) is ok


def test_get_provider_routes_by_prefix():
    assert get_provider("anthropic/claude-haiku-4-5") == "anthropic"
    assert get_provider("gpt-5.4-mini") == "openai"
    assert set(gaia.PROVIDER_SEMAPHORES) >= {"openai", "anthropic"}


def test_gaia_output_defaults():
    out = GaiaOutput(is_solvable=False)
    assert out.final_answer == "" and out.unsolvable_reason == ""


# --- solve_problem --------------------------------------------------------------

def test_solve_problem_sends_system_then_user_and_schema(fake_llm):
    out = asyncio.run(gaia.solve_problem("gpt-5.4-mini", "Capital of France?"))
    assert out.final_answer == "Paris"
    kw = fake_llm.calls[0]
    assert [m["role"] for m in kw["messages"]] == ["system", "user"]
    assert kw["messages"][1]["content"] == "Capital of France?"
    assert kw["response_format"] is GaiaOutput


@pytest.mark.parametrize("content,finish", [(None, "stop"), ('{"x": 1}', "refusal")])
def test_solve_problem_refusal_or_empty_is_unsolvable(fake_llm, content, finish):
    fake_llm.state["reply"] = lambda kw: fake_response(content, finish)
    out = asyncio.run(gaia.solve_problem("gpt-5.4-mini", "q"))
    assert out.is_solvable is False and out.final_answer == ""
    assert finish in out.unsolvable_reason


# --- evaluate / run_experiment --------------------------------------------------

def test_evaluate_never_raises(fake_llm):
    fake_llm.state["reply"] = lambda kw: RuntimeError("rate limited")
    r = asyncio.run(gaia.evaluate_gaia_single(PROBLEM, "gpt-5.4-mini"))
    assert r["correct"] is False and r["is_solvable"] is None and "rate limited" in r["error"]


def test_evaluate_bad_json_is_an_error_not_a_crash(fake_llm):
    fake_llm.state["reply"] = lambda kw: fake_response("not json")
    r = asyncio.run(gaia.evaluate_gaia_single(PROBLEM, "gpt-5.4-mini"))
    assert r["correct"] is False and "error" in r


def test_run_experiment_groups_every_pair_by_model(fake_llm):
    # Model "b" always answers wrong, so per-model grouping must not mix results.
    def reply(kw):
        ans = "Paris" if kw["model"] == "a" else "Lyon"
        return fake_response(f'{{"is_solvable": true, "final_answer": "{ans}"}}')
    fake_llm.state["reply"] = reply

    problems = [dict(PROBLEM, task_id=f"t{i}") for i in range(3)]
    results = asyncio.run(gaia.run_experiment(problems, ["a", "anthropic/b"]))

    assert list(results) == ["a", "anthropic/b"]
    assert len(fake_llm.calls) == 6                       # problems x models
    for model, rs in results.items():
        assert {r["model"] for r in rs} == {model}
        assert sorted(r["task_id"] for r in rs) == ["t0", "t1", "t2"]
    assert all(r["correct"] for r in results["a"])
    assert not any(r["correct"] for r in results["anthropic/b"])


# --- agent path (ch04) -------------------------------------------------------------

def test_run_experiment_with_tools_uses_agent_and_records_steps(monkeypatch):
    from agent import llm as llm_mod
    from conftest import ScriptedLlm, call

    def fake_client(model):
        return ScriptedLlm(
            call("calculator", "c1", operator="add", first_number=1, second_number=1),
            call("final_answer", "c2", output={"is_solvable": True, "final_answer": "Paris"}),
        )

    monkeypatch.setattr(llm_mod, "LlmClient", fake_client)
    from agent.tools import calculator

    results = asyncio.run(gaia.run_experiment([PROBLEM], ["m"], tools=[calculator]))
    r = results["m"][0]
    assert r["correct"] is True and r["steps"] == 2 and r["is_solvable"] is True


def test_agent_path_reports_missing_final_answer(monkeypatch):
    from agent import llm as llm_mod
    from conftest import ScriptedLlm, call

    # Never calls final_answer -> runs out of steps -> error row, not a crash
    monkeypatch.setattr(llm_mod, "LlmClient", lambda model: ScriptedLlm(call("calculator", operator="add", first_number=1, second_number=1)))
    from agent.tools import calculator

    r = asyncio.run(gaia.evaluate_gaia_agent_single(PROBLEM, "m", [calculator]))
    assert r["correct"] is False and r["steps"] == 15 and "final" in r["error"]
