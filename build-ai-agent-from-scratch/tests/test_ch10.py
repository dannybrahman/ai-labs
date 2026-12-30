"""Ch10 invariants: official GAIA scoring, tool-usage tracking, judges and OPR, .docx reading. No network."""

import asyncio
import zipfile

import pytest

import main
from agent.eval import gaia
from agent.eval.gaia import gaia_scorer, is_correct, tools_used
from agent.eval.judge import JudgeVerdict, judge, overall_pass_rate, pass_rate_by_metric
from agent.tools import read_file
from conftest import ScriptedLlm, call, say


# --- official GAIA scorer ----------------------------------------------------------------------

@pytest.mark.parametrize("prediction,truth,official,exact", [
    ("1000", "1000", True, True),
    ("$1,000", "1000", True, False),          # number: $ , % stripped
    ("17.0", "17", True, False),              # compared as floats
    ("17 thousand", "17", False, False),      # still not a number
    ("Paris.", "Paris", True, False),         # string: punctuation and whitespace ignored
    ("New  York", "new york", True, False),
    ("apple, banana", "apple,banana", True, False),   # list: element by element
    ("banana, apple", "apple, banana", False, False),  # order matters
    ("1, 2, 3", "1,2", False, False),          # length must match
    ("$5, cat", "5, cat", True, False),       # numeric and string elements mixed
    (None, "x", False, False),
])
def test_gaia_scorer_vs_exact_match(prediction, truth, official, exact):
    assert gaia_scorer(prediction, truth) is official
    assert is_correct(prediction, truth) is exact


def test_official_scorer_is_never_stricter_on_plain_answers():
    for pred, truth in [("Paris", "Paris"), ("42", "42"), ("a, b", "a, b")]:
        assert is_correct(pred, truth) and gaia_scorer(pred, truth)


# --- agent results record tools and the official score -----------------------------------------

def test_agent_result_records_tools_used_and_official_score(monkeypatch):
    from agent.tools import tool

    @tool
    def lookup(q: str) -> str:
        """Look up."""
        return "1,000"

    llm = ScriptedLlm(
        call("lookup", id="c1", q="x"),
        call("lookup", id="c2", q="y"),
        call("final_answer", id="c3", output={"is_solvable": True, "final_answer": "$1,000"}),
    )
    monkeypatch.setattr("agent.llm.LlmClient", lambda model: llm)
    problem = {"task_id": "t", "Question": "q", "Final answer": "1000"}
    r = asyncio.run(gaia.evaluate_gaia_agent_single(problem, "m", [lookup]))
    assert r["correct"] is False and r["correct_official"] is True
    assert r["tools_used"] == {"lookup": 2, "final_answer": 1}


def test_tools_used_counts_calls():
    from agent import ExecutionContext
    from agent.types import Event, ToolCall
    ctx = ExecutionContext()
    ctx.add_event(Event(execution_id="e", author="a", content=[
        ToolCall(tool_call_id="1", name="search", arguments={}),
        ToolCall(tool_call_id="2", name="search", arguments={}),
    ]))
    assert tools_used(ctx) == {"search": 2}


def test_summary_reports_official_accuracy_and_tool_usage():
    rows = [
        {"task_id": "a", "correct": False, "correct_official": True, "tools_used": {"search_web": 2}, "steps": 3},
        {"task_id": "b", "correct": True, "correct_official": True, "tools_used": {"search_web": 1, "execute_python": 1}, "steps": 2},
    ]
    s = main.summarize([{"m": rows}], [{"task_id": "a"}, {"task_id": "b"}])["m"]
    assert s["accuracy"] == 0.5 and s["accuracy_official"] == 1.0
    assert s["tool_calls_per_problem"] == {"search_web": 1.5, "execute_python": 0.5}


def test_summary_of_old_rows_has_no_official_accuracy():
    s = main.summarize([{"m": [{"task_id": "a", "correct": True}]}], [{"task_id": "a"}])["m"]
    assert s["accuracy_official"] is None and s["tool_calls_per_problem"] == {}


# --- judges and OPR ----------------------------------------------------------------------------

class FakeAsk:
    """Stands in for LlmClient.ask: records the prompt, returns a fixed verdict."""

    def __init__(self, score):
        self.score, self.prompts = score, []

    async def ask(self, prompt, response_format=None):
        self.prompts.append(prompt)
        return response_format(reasoning="because", score=self.score)


def test_judge_fills_the_template_and_returns_a_verdict():
    llm = FakeAsk(4)
    v = asyncio.run(judge(llm, "answer_relevancy", question="Capital of France?", answer="Paris"))
    assert v == JudgeVerdict(reasoning="because", score=4)
    assert "Capital of France?" in llm.prompts[0] and "evaluation judge" in llm.prompts[0]
    with pytest.raises(KeyError):
        asyncio.run(judge(llm, "citation_reliability", question="q", answer="a"))   # missing `sources`


def test_verdict_score_is_bounded():
    with pytest.raises(ValueError):
        JudgeVerdict(reasoning="x", score=7)


def test_opr_requires_every_metric_to_pass():
    cases = [
        {"answer_relevancy": 5, "requirement_compliance": 4},   # passes
        {"answer_relevancy": 5, "requirement_compliance": 3},   # one metric fails -> case fails
        {"answer_relevancy": 2},                                # fails
        {"answer_relevancy": 4, "citation_reliability": 5},     # passes
    ]
    assert overall_pass_rate(cases) == 0.5
    assert pass_rate_by_metric(cases) == {"answer_relevancy": 0.75, "citation_reliability": 1.0,
                                          "requirement_compliance": 0.5}
    assert overall_pass_rate(cases, threshold=3) == 0.75
    assert overall_pass_rate([]) == 0.0


# --- .docx -------------------------------------------------------------------------------------

def make_docx(path, paragraphs):
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    body = "".join(f'<w:p><w:r><w:t>{a}</w:t></w:r><w:r><w:t>{b}</w:t></w:r></w:p>' for a, b in paragraphs)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", f'<w:document xmlns:w="{w}"><w:body>{body}<w:p/></w:body></w:document>')


def test_read_docx(tmp_path):
    f = tmp_path / "gifts.docx"
    make_docx(f, [("Harry: ", "Fishing"), ("Fred: ", "Chess"), ("Sara: ", "Yoga")])
    assert read_file(str(f)) == "   1 | Harry: Fishing\n   2 | Fred: Chess\n   3 | Sara: Yoga"   # runs joined, empty <w:p/> dropped
    assert read_file(str(f), start_line=2, end_line=2) == "   2 | Fred: Chess"
