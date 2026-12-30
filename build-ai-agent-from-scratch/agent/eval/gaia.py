"""GAIA Level 1 baseline: how far does a bare LLM get with *no* tools? (Listings 2.10–2.17)

This is the "before" picture. The rest of the book adds tools, a ReAct loop, memory, etc.
and re-runs the same benchmark, so this file's numbers are the baseline everything else beats.

Kept close to the book's `scratch_agents/eval/gaia.py`.
ch04 adds `evaluate_gaia_agent_single`: the same problems, but solved by the ReAct Agent with tools.
ch05 adds attachments: with `files_dir`, the question tells the agent where its attached file is
(Listing 5.22), so file tools can open it.
ch10 adds measurement fixes:
  - gaia_scorer: GAIA's official scoring rule, recorded as `correct_official` next to the book's
    exact-match `correct`. Exact match counts "$1,000" vs "1000" or "Paris." vs "Paris" as wrong;
    the leaderboard doesn't. `correct` stays the headline number so old runs remain comparable;
    `python main.py rescore` adds the official number to saved runs.
  - tools_used: how many times each tool was called, per problem, so a run shows whether a new
    tool was actually used (not just whether accuracy moved)
"""

import asyncio
import re
import string
from collections import Counter

from litellm import acompletion
from pydantic import BaseModel
from tqdm.asyncio import tqdm_asyncio


class GaiaOutput(BaseModel):
    """Structured answer. `is_solvable` makes the model say "I can't" instead of guessing,
    so we can tell 'wrong answer' apart from 'knew it lacked a capability' (e.g. needs web/files)."""

    is_solvable: bool
    unsolvable_reason: str = ""
    final_answer: str = ""


# The official GAIA answer-format rules: scoring is exact match, so formatting is part of the task.
gaia_prompt = """You are a general AI assistant. I will ask you a question.
First, determine if you can solve this problem with your current capabilities and set "is_solvable" accordingly.
If you can solve it, set "is_solvable" to true and provide your answer in "final_answer".
If you cannot solve it, set "is_solvable" to false and explain why in "unsolvable_reason".
Your final answer should be a number OR as few words as possible OR a comma-separated list of numbers and/or strings.
If you are asked for a number, don't use a comma to write your number neither use units such as $ or percent sign unless specified otherwise.
If you are asked for a string, don't use articles, neither abbreviations (e.g., for cities), and write the digits in plain text unless specified otherwise.
If you are asked for a comma-separated list, apply the above rules depending on whether the element is a number or a string."""

# Each provider has its own rate limits, so each gets its own concurrency cap.
PROVIDER_SEMAPHORES = {
    "openai": asyncio.Semaphore(30),
    "anthropic": asyncio.Semaphore(10),
}


def get_provider(model: str) -> str:
    """LiteLLM routes by prefix: 'anthropic/...' goes to Anthropic, bare names default to OpenAI."""
    return "anthropic" if model.startswith("anthropic/") else "openai"


def is_correct(prediction: str | None, answer: str) -> bool:
    """Exact match after trimming and lowercasing. Strict on purpose (that's GAIA's metric),
    so '1,000' vs '1000' or 'Paris.' vs 'Paris' count as wrong."""
    if prediction is None:
        return False
    return prediction.strip().lower() == answer.strip().lower()


# --- GAIA's official scorer (from the GAIA leaderboard's scorer.py) --------------------------------

def normalize_number_str(number_str: str) -> float:
    """'$1,000' -> 1000.0. Anything that still isn't a number becomes inf (never equal)."""
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    try:
        return float(number_str)
    except ValueError:
        return float("inf")


def split_string(s: str, char_list: tuple = (",", ";")) -> list[str]:
    return re.split(f"[{''.join(char_list)}]", s)


def normalize_str(input_str: str, remove_punct: bool = True) -> str:
    """Lowercase, drop all whitespace, and (by default) all punctuation."""
    no_spaces = re.sub(r"\s", "", input_str)
    if remove_punct:
        return no_spaces.lower().translate(str.maketrans("", "", string.punctuation))
    return no_spaces.lower()


def _is_float(element) -> bool:
    try:
        float(element)
        return True
    except (TypeError, ValueError):
        return False


def gaia_scorer(model_answer: str | None, ground_truth: str) -> bool:
    """The leaderboard's rule. The *ground truth's* shape decides how to compare:
    a number -> compare as numbers; contains ',' or ';' -> compare element by element (same length);
    otherwise -> compare normalized strings."""
    if model_answer is None:
        model_answer = "None"
    if _is_float(ground_truth):
        return normalize_number_str(model_answer) == float(ground_truth)
    if any(char in ground_truth for char in [",", ";"]):
        gt_elems = split_string(ground_truth)
        ma_elems = split_string(model_answer)
        if len(gt_elems) != len(ma_elems):
            return False
        for ma_elem, gt_elem in zip(ma_elems, gt_elems):
            if _is_float(gt_elem):
                if normalize_number_str(ma_elem) != float(gt_elem):
                    return False
            elif normalize_str(ma_elem, remove_punct=False) != normalize_str(gt_elem, remove_punct=False):
                return False
        return True
    return normalize_str(model_answer) == normalize_str(ground_truth)


def tools_used(context) -> dict[str, int]:
    """Tool name -> number of calls in a run (final_answer and transfers included)."""
    from agent.types import ToolCall
    return dict(Counter(c.name for e in context.events for c in e.content if isinstance(c, ToolCall)))


async def solve_problem(model: str, question: str) -> GaiaOutput:
    """One LLM call, no tools. A refusal or empty content becomes 'unsolvable' rather than a crash."""
    provider = get_provider(model)

    async with PROVIDER_SEMAPHORES[provider]:
        response = await acompletion(
            model=model,
            messages=[
                {"role": "system", "content": gaia_prompt},
                {"role": "user", "content": question},
            ],
            response_format=GaiaOutput,
            num_retries=2,
        )
        finish_reason = response.choices[0].finish_reason
        content = response.choices[0].message.content

        if finish_reason == "refusal" or content is None:
            return GaiaOutput(
                is_solvable=False,
                unsolvable_reason=f"Model refused to answer (finish_reason: {finish_reason})",
                final_answer="",
            )
        return GaiaOutput.model_validate_json(content)


async def evaluate_gaia_single(problem: dict, model: str) -> dict:
    """Score one (problem, model) pair. Never raises: one failing call shouldn't kill a 100-call run."""
    try:
        output = await solve_problem(model, problem["Question"])
        return {
            "task_id": problem["task_id"],
            "model": model,
            "correct": is_correct(output.final_answer, problem["Final answer"]),
            "correct_official": gaia_scorer(output.final_answer, problem["Final answer"]),
            "is_solvable": output.is_solvable,
            "prediction": output.final_answer,
            "answer": problem["Final answer"],
            "unsolvable_reason": output.unsolvable_reason,
        }
    except Exception as e:
        return {
            "task_id": problem["task_id"],
            "model": model,
            "correct": False,
            "is_solvable": None,
            "prediction": None,
            "answer": problem["Final answer"],
            "error": str(e),
        }


def question_with_attachment(problem: dict, files_dir=None) -> str:
    """The question, plus the attached file's location when there is one (Listing 5.22)."""
    question = problem["Question"]
    if files_dir is not None and problem.get("file_name"):
        from pathlib import Path
        question += f"\n\nThe attached file is located at: {Path(files_dir) / problem['file_name']}\n"
    return question


async def evaluate_gaia_agent_single(
    problem: dict, model: str, tools: list, max_steps: int = 15, files_dir=None, agent_kwargs: dict | None = None
) -> dict:
    """Same scoring, but solved by the ReAct Agent with tools (Listings 4.31-4.33).
    GaiaOutput becomes the agent's output_type, so it must finish through the final_answer tool."""
    from agent.agent import Agent  # local import: agent.agent -> agent.llm -> litellm is heavy
    from agent.llm import LlmClient

    try:
        agent = Agent(
            model=LlmClient(model=model),
            tools=tools,
            instructions=gaia_prompt,
            output_type=GaiaOutput,
            max_steps=max_steps,
            **(agent_kwargs or {}),
        )
        result = await agent.run(question_with_attachment(problem, files_dir))
        output = result.output
        if output is None:
            return {
                "task_id": problem["task_id"],
                "model": model,
                "correct": False,
                "is_solvable": None,
                "prediction": None,
                "answer": problem["Final answer"],
                "error": "Agent did not return a final GaiaOutput",
                "steps": result.context.current_step,
                "tools_used": tools_used(result.context),
            }
        if not isinstance(output, GaiaOutput):
            output = GaiaOutput.model_validate(output)

        return {
            "task_id": problem["task_id"],
            "model": model,
            "correct": is_correct(output.final_answer, problem["Final answer"]),
            "correct_official": gaia_scorer(output.final_answer, problem["Final answer"]),
            "is_solvable": output.is_solvable,
            "prediction": output.final_answer,
            "answer": problem["Final answer"],
            "unsolvable_reason": output.unsolvable_reason,
            "steps": result.context.current_step,
            "tools_used": tools_used(result.context),
        }
    except Exception as e:
        return {
            "task_id": problem["task_id"],
            "model": model,
            "correct": False,
            "is_solvable": None,
            "prediction": None,
            "answer": problem["Final answer"],
            "error": str(e),
        }


async def run_experiment(
    problems: list[dict],
    models: list[str],
    tools: list | None = None,
    max_steps: int = 15,
    files_dir=None,
    agent_kwargs: dict | None = None,
) -> dict[str, list]:
    """Run every (problem, model) pair concurrently, then group results by model.
    tools=None: one bare LLM call per problem (ch02). tools=[...]: a full agent run per problem (ch04).
    files_dir: folder holding the attachments, mentioned in the question (ch05; agent runs only).
    agent_kwargs: extra Agent arguments, e.g. after_tool_callbacks."""
    if tools is None:
        tasks = [evaluate_gaia_single(problem, model) for problem in problems for model in models]
    else:
        tasks = [
            evaluate_gaia_agent_single(problem, model, tools, max_steps, files_dir, agent_kwargs)
            for problem in problems
            for model in models
        ]
    all_results = await tqdm_asyncio.gather(*tasks)

    results = {model: [] for model in models}
    for result in all_results:
        results[result["model"]].append(result)
    return results
