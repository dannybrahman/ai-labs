from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from spectrum.common import RATES, expected_answer, get_exchange_rate, is_correct, result_from_messages

from conftest import CORRECT, call


def test_answer_key():
    # Hand-checked: 1003 (GBP 7000 -> 8890 < 10k, 17% > 15%), 1005 (JPY -> 9380, 16%),
    # 1007 (12500, 22% > 20%), 1010 (9999 just under 10k, 16%), 1012 (EUR -> 9936, 16%).
    assert expected_answer() == CORRECT


def test_exchange_rate_is_case_insensitive_and_rejects_unknown():
    assert get_exchange_rate(" eur ") == RATES["EUR"]
    try:
        get_exchange_rate("XYZ")
    except ValueError as e:
        assert "Known" in str(e)
    else:
        raise AssertionError("unknown currency should raise")


def test_is_correct():
    assert is_correct(CORRECT)
    assert is_correct({"ids": list(reversed(CORRECT["ids"])), "total_usd": 50706})  # order, rounding
    assert not is_correct({"ids": CORRECT["ids"][:-1], "total_usd": 50705})  # missing an id
    assert not is_correct({"ids": CORRECT["ids"], "total_usd": 50000})  # wrong total
    assert not is_correct(None)  # never submitted
    assert not is_correct({"ids": "oops"})  # malformed


def test_result_from_messages_counts_and_takes_last_submit():
    msgs = [
        HumanMessage("task"),
        AIMessage("", tool_calls=[call("submit_answer", {"ids": [1], "total_usd": 1}, "a")],
                  usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110,
                                  "input_token_details": {"cache_read": 40}}),
        ToolMessage("ok", tool_call_id="a"),
        AIMessage("", tool_calls=[call("submit_answer", CORRECT, "b")],
                  usage_metadata={"input_tokens": 200, "output_tokens": 20, "total_tokens": 220}),
        ToolMessage("ok", tool_call_id="b"),
        AIMessage("bye"),
    ]
    r = result_from_messages("x", msgs)
    assert (r.steps, r.input_tokens, r.output_tokens, r.cached_input_tokens) == (3, 300, 30, 40)
    assert r.tool_calls == ["submit_answer", "submit_answer"]
    assert r.answer == CORRECT and r.correct and r.final_text == "bye"
