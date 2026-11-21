"""Command-line entry point for the `agent` package.

    python main.py eval                                # agent + local search tools, 20 Level 1 problems
    python main.py eval --tools none                   # bare-LLM baseline (Ch 2 style)
    python main.py eval --tools mcp --limit 10         # agent + Tavily's hosted MCP server
    python main.py eval -m gpt-5.4-mini -m anthropic/claude-haiku-4-5 --repeats 3

Every eval run is saved to runs/gaia/<timestamp>_<label>.json with its config, the git commit,
per-problem results and a summary, so runs from different versions of `agent/` can be compared.
Use --repeats: the Ch 2 experiments showed that a single run on 20 problems moves by a few points
just from sampling noise.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs" / "gaia"
TOOLSETS = ("none", "search", "mcp", "mcp-local")


# ----------------------------------------------------------------------------- CLI

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="main.py", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("eval", help="Evaluate on the GAIA benchmark (validation split)")
    ev.add_argument("-m", "--model", action="append", dest="models",
                    help="LiteLLM model id; repeat for several (default: gpt-5.4-mini)")
    ev.add_argument("--tools", choices=TOOLSETS, default="search",
                    help="none = one bare LLM call per problem; search = agent + calculator + Tavily "
                         "search (in-process); mcp = agent + Tavily's hosted MCP server; mcp-local = "
                         "agent + Tavily MCP server started via npx, as in the book (default: search)")
    ev.add_argument("--level", type=int, choices=(1, 2, 3), default=1, help="GAIA level (default: 1)")
    ev.add_argument("--limit", type=int, default=20, help="number of problems, from the start (default: 20)")
    ev.add_argument("--offset", type=int, default=0, help="skip this many problems first (default: 0)")
    ev.add_argument("--skip-files", action="store_true",
                    help="drop problems that come with an attached file (the agent can't read files yet)")
    ev.add_argument("--max-steps", type=int, default=15, help="agent step limit (default: 15, as in the book)")
    ev.add_argument("--repeats", type=int, default=1, help="run everything N times to see the noise (default: 1)")
    ev.add_argument("--label", default="", help="short note saved with the run, e.g. 'better tool docs'")
    ev.add_argument("--no-save", action="store_true", help="don't write a results file")
    ev.set_defaults(func=cmd_eval)
    return parser


# ----------------------------------------------------------------------------- eval

async def build_tools(toolset: str) -> list | None:
    """Map a --tools name to the tool list handed to the agent. None means no agent at all."""
    if toolset == "none":
        return None
    from agent.tools import calculator, search_web
    if toolset == "search":
        return [calculator, search_web]
    if toolset in ("mcp", "mcp-local"):
        from agent.tools import load_mcp_tools, tavily_connection
        return await load_mcp_tools(tavily_connection(remote=toolset == "mcp"))
    raise ValueError(f"unknown toolset {toolset!r}")


def load_problems(level: int, offset: int, limit: int, skip_files: bool) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("gaia-benchmark/GAIA", f"2023_level{level}", split="validation")
    problems = [dict(p) for p in ds]
    if skip_files:
        problems = [p for p in problems if not p.get("file_name")]
    return problems[offset: offset + limit]


def summarize(runs: list[dict[str, list]], problems: list[dict]) -> dict[str, dict]:
    """Per-model summary over all repeats. `runs` is a list of run_experiment() outputs."""
    has_file = {p["task_id"]: bool(p.get("file_name")) for p in problems}
    summary = {}
    for model in runs[0]:
        scores = [sum(r["correct"] for r in run[model]) for run in runs]
        rows = [r for run in runs for r in run[model]]
        steps = [r["steps"] for r in rows if r.get("steps") is not None]
        no_file = [r for r in rows if not has_file.get(r["task_id"])]
        summary[model] = {
            "n_problems": len(problems),
            "scores": scores,
            "mean_correct": statistics.mean(scores),
            "min_correct": min(scores),
            "max_correct": max(scores),
            "accuracy": statistics.mean(scores) / len(problems) if problems else 0.0,
            "judged_solvable": sum(r.get("is_solvable") is True for r in rows) / len(runs),
            "errors": sum("error" in r for r in rows) / len(runs),
            "mean_steps": statistics.mean(steps) if steps else None,
            "accuracy_without_file_problems": (
                sum(r["correct"] for r in no_file) / len(no_file) if no_file else None
            ),
        }
    return summary


def print_summary(summary: dict[str, dict], cost_usd: float, seconds: float) -> None:
    for model, s in summary.items():
        spread = f" (runs: {s['scores']})" if len(s["scores"]) > 1 else ""
        steps = f"{s['mean_steps']:.1f}" if s["mean_steps"] is not None else "-"
        nofile = s["accuracy_without_file_problems"]
        print(f"\n{model}")
        print(f"  correct        {s['mean_correct']:.1f}/{s['n_problems']} = {s['accuracy']:.0%}{spread}")
        print(f"  no-file subset {nofile:.0%}" if nofile is not None else "  no-file subset -")
        print(f"  judged solvable {s['judged_solvable']:.1f}   errors {s['errors']:.1f}   mean steps {steps}")
    print(f"\ncost ${cost_usd:.4f}   time {seconds:.0f}s")


def git_state() -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""
    return {"commit": git("rev-parse", "--short", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "agent"))}


def cmd_eval(args: argparse.Namespace) -> int:
    # One event loop for the whole run: agent.eval.gaia's semaphores bind to the first loop
    # that waits on them, so a second asyncio.run() per repeat would crash.
    return asyncio.run(_eval(args))


async def _eval(args: argparse.Namespace) -> int:
    from agent.eval.gaia import run_experiment

    models = args.models or ["gpt-5.4-mini"]
    problems = load_problems(args.level, args.offset, args.limit, args.skip_files)
    if not problems:
        print("No problems selected.", file=sys.stderr)
        return 1
    tools = await build_tools(args.tools)

    n_files = sum(bool(p.get("file_name")) for p in problems)
    print(f"GAIA level {args.level}: {len(problems)} problems ({n_files} with files) x {len(models)} model(s) "
          f"x {args.repeats} repeat(s), tools={args.tools}"
          + (f" [{', '.join(getattr(t, 'name', None) or t.__name__ for t in tools)}]" if tools else ""))

    cost = CostTracker.install()
    t0 = time.perf_counter()
    runs = []
    for i in range(args.repeats):
        if args.repeats > 1:
            print(f"\nrepeat {i + 1}/{args.repeats}")
        runs.append(await run_experiment(problems, models, tools=tools, max_steps=args.max_steps))
    seconds = time.perf_counter() - t0

    summary = summarize(runs, problems)
    print_summary(summary, cost.usd, seconds)

    if not args.no_save:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        slug = "-".join(filter(None, [args.tools, *(m.split("/")[-1] for m in models), args.label.replace(" ", "_")]))
        path = RUNS_DIR / f"{stamp}_{slug}.json"
        path.write_text(json.dumps({
            "config": {k: v for k, v in vars(args).items() if k != "func"} | {"models": models},
            "git": git_state(),
            "timestamp": stamp,
            "cost_usd": cost.usd,
            "seconds": seconds,
            "summary": summary,
            "runs": runs,
        }, indent=2, default=str))
        print(f"saved {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")
    return 0


class CostTracker:
    """Sums LiteLLM's per-call cost for every async completion (the agent and the baseline both use acompletion)."""

    @classmethod
    def install(cls):
        import litellm
        from litellm.integrations.custom_logger import CustomLogger

        class _Logger(CustomLogger):
            def __init__(self):
                super().__init__()
                self.usd = 0.0

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                self.usd += kwargs.get("response_cost") or 0.0

        logger = _Logger()
        litellm.callbacks = [*getattr(litellm, "callbacks", []), logger]
        return logger


# ----------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=True)  # override: ~/.zshrc exports a different OpenAI key

    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
