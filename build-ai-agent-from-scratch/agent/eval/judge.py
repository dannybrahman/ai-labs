"""LLM-as-judge and the Overall Pass Rate (Ch 10).

Some agent outputs can't be scored by exact match: an explanation, a research summary. A second
LLM grades them against a rubric instead (the prompts in agent/eval/prompts.py).

Changes from the book:
  - Structured verdicts. The book's prompts ask for "a rating and a brief explanation" as free text,
    and its OPR example uses hand-written pass/fail values. Here the judge answers in JSON
    (score 1-5 plus reasoning), so a pass is just `score >= threshold`.
  - OPR follows the definition in the book's prompts.py: (# test cases where *every* metric passes)
    / (# test cases). The book's notebook instead averages pass/fail over all (case, metric) rows,
    which is a different and more lenient number. pass_rate_by_metric gives the per-metric view.

A judge is itself a model with its own errors. Before trusting a metric, check it on answers whose
grade you already know (a clearly bad answer must fail), and expect some variation between runs.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent.eval.prompts import (
    ANSWER_RELEVANCY_PROMPT,
    CITATION_RELIABILITY_PROMPT,
    EVALUATION_SYSTEM_PROMPT,
    REQUIREMENT_COMPLIANCE_PROMPT,
)

METRIC_PROMPTS = {
    "answer_relevancy": ANSWER_RELEVANCY_PROMPT,            # fields: question, answer
    "citation_reliability": CITATION_RELIABILITY_PROMPT,    # fields: question, answer, sources
    "requirement_compliance": REQUIREMENT_COMPLIANCE_PROMPT,  # fields: question, requirements, answer
}
PASS_THRESHOLD = 4  # on the 1-5 scale: "mostly" or better


class JudgeVerdict(BaseModel):
    reasoning: str = Field(description="Brief explanation, written before deciding the score")
    score: int = Field(ge=1, le=5, description="1 (worst) to 5 (best)")


async def judge(llm, metric: str, **fields) -> JudgeVerdict:
    """Grade one answer on one metric. `llm` is an LlmClient (or anything with the same `ask`).
    Raises KeyError for a missing template field, and whatever `ask` raises on a bad response."""
    prompt = f"{EVALUATION_SYSTEM_PROMPT}\n\n{METRIC_PROMPTS[metric].format(**fields)}"
    return await llm.ask(prompt, response_format=JudgeVerdict)


def passed(score: int, threshold: int = PASS_THRESHOLD) -> bool:
    return score >= threshold


def overall_pass_rate(cases: list[dict[str, int]], threshold: int = PASS_THRESHOLD) -> float:
    """cases: one dict per test case, metric -> score. A case passes only if all its metrics pass."""
    if not cases:
        return 0.0
    return sum(all(passed(s, threshold) for s in case.values()) for case in cases) / len(cases)


def pass_rate_by_metric(cases: list[dict[str, int]], threshold: int = PASS_THRESHOLD) -> dict[str, float]:
    """Metric -> fraction of the cases that have that metric which pass it."""
    rates = {}
    for metric in sorted({m for case in cases for m in case}):
        scores = [case[metric] for case in cases if metric in case]
        rates[metric] = sum(passed(s, threshold) for s in scores) / len(scores)
    return rates
