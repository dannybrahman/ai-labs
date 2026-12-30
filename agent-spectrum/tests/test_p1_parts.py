from langchain_core.messages import ToolMessage

from spectrum.common import result_from_messages
from spectrum.p1_parts import run_loop

from conftest import CORRECT, ai, call


def test_runs_to_the_closing_message(scripted):
    msgs = run_loop(scripted())
    r = result_from_messages("p1", msgs)
    assert r.steps == 4 and r.correct
    assert msgs[-1].type == "ai" and not msgs[-1].tool_calls


def test_every_tool_call_gets_exactly_one_matching_result(scripted):
    msgs = run_loop(scripted())
    call_ids = [tc["id"] for m in msgs if m.type == "ai" for tc in m.tool_calls]
    result_ids = [m.tool_call_id for m in msgs if isinstance(m, ToolMessage)]
    assert call_ids == result_ids  # same ids, same order, none missing or extra
    # and each result comes after its call
    for m_i, m in enumerate(msgs):
        if isinstance(m, ToolMessage):
            assert any(tc["id"] == m.tool_call_id for prev in msgs[:m_i] if prev.type == "ai"
                       for tc in prev.tool_calls)


def test_tool_errors_are_reported_to_the_model_not_raised(scripted):
    msgs = run_loop(scripted([ai(call("get_exchange_rate", {"currency": "XYZ"}, "e1")), ai(text="ok")]))
    err = next(m for m in msgs if isinstance(m, ToolMessage))
    assert err.content.startswith("Error:") and "XYZ" in err.content


def test_unknown_tool_is_an_error_message_too(scripted):
    msgs = run_loop(scripted([ai(call("rm_rf", {}, "e2")), ai(text="ok")]))
    assert next(m for m in msgs if isinstance(m, ToolMessage)).content.startswith("Error:")


def test_max_steps_caps_a_model_that_never_stops(scripted):
    forever = [ai(call("list_files", {}, f"l{i}")) for i in range(50)]
    msgs = run_loop(scripted(forever), max_steps=3)
    assert sum(m.type == "ai" for m in msgs) == 3


def test_stop_on_submit_skips_the_closing_message(scripted):
    msgs = run_loop(scripted(), stop_on_submit=True)
    r = result_from_messages("p1", msgs)
    assert r.steps == 3 and r.answer == CORRECT
    assert isinstance(msgs[-1], ToolMessage)  # the submit result is the last thing
