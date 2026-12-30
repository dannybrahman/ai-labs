"""Command-line entry point for the `agent` package.

    python main.py eval                                # agent + local search tools, 20 Level 1 problems
    python main.py eval --tools none                   # bare-LLM baseline (Ch 2 style)
    python main.py eval --tools mcp --limit 10         # agent + Tavily's hosted MCP server
    python main.py eval -m gpt-5.4-mini -m anthropic/claude-haiku-4-5 --repeats 3
    python main.py eval --files --compress            # + file tools and attachments, + search compression (Ch 5)
    python main.py eval --optimize-context 20000      # compact/summarize requests above 20k tokens (Ch 6)
    python main.py eval --plan --reflect              # + create_tasks and reflection tools (Ch 7)
    python main.py eval --files --code                # + E2B sandbox: execute_python, bash, upload (Ch 8)
    python main.py eval --researcher                  # search runs in a researcher sub-agent (Ch 9)

Every eval run is saved to runs/gaia/<timestamp>_<label>.json with its config, the git commit,
per-problem results and a summary, so runs from different versions of `agent/` can be compared.
Use --repeats: the Ch 2 experiments showed that a single run on 20 problems moves by a few points
just from sampling noise.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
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
                    help="drop problems that come with an attached file")
    ev.add_argument("--files", action="store_true",
                    help="give the agent file tools and tell it where each problem's attachment is (Ch 5); "
                         "attachments are downloaded once to data/gaia_cache and copied to a fresh temp workspace")
    ev.add_argument("--compress", action="store_true",
                    help="compress long search results to the 3 most relevant chunks (Ch 5 search_compressor)")
    ev.add_argument("--optimize-context", type=int, metavar="TOKENS", default=None,
                    help="above TOKENS, compact tool results and then summarize old steps before each LLM call "
                         "(Ch 6 ContextOptimizer); summaries use --summary-model")
    ev.add_argument("--plan", action="store_true",
                    help="add the create_tasks planning tool (Ch 7)")
    ev.add_argument("--reflect", action="store_true",
                    help="add the reflection tool (Ch 7)")
    ev.add_argument("--code", action="store_true",
                    help="run each problem with an E2B sandbox: execute_python, bash_tool, upload_file "
                         "(Ch 8; needs E2B_API_KEY)")
    ev.add_argument("--researcher", action="store_true",
                    help="move the search tools into a researcher sub-agent called through AgentTool (Ch 9): "
                         "raw search results stay in its context, the main agent only sees its answer")
    ev.add_argument("--researcher-model", default="gpt-5.4-mini",
                    help="model for the --researcher sub-agent (default: gpt-5.4-mini)")
    ev.add_argument("--summary-model", default="gpt-5.4-mini", help="model for context summaries (default: gpt-5.4-mini)")
    ev.add_argument("--media-model", default="gpt-5.4-mini",
                    help="model read_media_file uses for images and PDFs (book: gpt-5.5; default: gpt-5.4-mini)")
    ev.add_argument("--max-steps", type=int, default=15, help="agent step limit (default: 15, as in the book)")
    ev.add_argument("--repeats", type=int, default=1, help="run everything N times to see the noise (default: 1)")
    ev.add_argument("--label", default="", help="short note saved with the run, e.g. 'better tool docs'")
    ev.add_argument("--no-save", action="store_true", help="don't write a results file")
    ev.set_defaults(func=cmd_eval)
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.command == "eval" and args.tools == "none" and (
            args.files or args.compress or args.optimize_context or args.plan or args.reflect or args.code or args.researcher):
        parser.error("--files, --compress, --optimize-context, --plan, --reflect, --code and --researcher "
                     "need an agent; "
                     "use --tools search, mcp or mcp-local")


# ----------------------------------------------------------------------------- eval

RESEARCHER_INSTRUCTIONS = """You are a research specialist. Use web search to find the information requested.
Answer with the specific facts asked for, the exact figures and names, and where you found them. Be concise."""


async def build_tools(toolset: str, files: bool = False, plan: bool = False, reflect: bool = False,
                      code: bool = False, researcher_model: str | None = None,
                      researcher_callbacks: list | None = None) -> list | None:
    """Map a --tools name (plus --files, --plan, --reflect, --code, --researcher) to the tool list handed
    to the agent. None means no agent at all.

    With researcher_model, every search tool of the toolset moves into a researcher Agent, and the main
    agent gets that agent as one AgentTool instead. researcher_callbacks are its after_tool_callbacks
    (so --compress still compresses the searches)."""
    if toolset == "none":
        return None
    from agent.tools import calculator, search_web
    if toolset == "search":
        tools = [calculator, search_web]
    elif toolset in ("mcp", "mcp-local"):
        from agent.tools import load_mcp_tools, tavily_connection
        tools = await load_mcp_tools(tavily_connection(remote=toolset == "mcp"))
    else:
        raise ValueError(f"unknown toolset {toolset!r}")
    if researcher_model:
        from agent import Agent, LlmClient
        from agent.tools import AgentTool
        search_tools = [t for t in tools if t is not calculator]
        researcher = Agent(
            model=LlmClient(model=researcher_model),
            name="researcher",
            description="Searches the web and returns the facts you ask for. It cannot see your conversation, "
                        "so make each request self-contained.",
            instructions=RESEARCHER_INSTRUCTIONS,
            tools=search_tools,
            max_steps=8,
            after_tool_callbacks=researcher_callbacks or [],
        )
        tools = [t for t in tools if t is calculator] + [AgentTool(researcher)]
    if files:
        from agent.tools import list_files, read_file, read_media_file, unzip_file
        tools = [*tools, unzip_file, list_files, read_file, read_media_file]
    if plan:
        from agent.planning import create_tasks
        tools = [*tools, create_tasks]
    if reflect:
        from agent.planning import reflection
        tools = [*tools, reflection]
    if code:  # execute_python itself is added by Agent(code_execution="e2b")
        from agent.tools import bash_tool, upload_file
        tools = [*tools, upload_file, bash_tool]
    return tools


def prepare_workspace(problems: list[dict], workspace: Path) -> int:
    """Download GAIA attachments once (about 10 MB, gated: needs HF_TOKEN) and copy the selected
    problems' files into `workspace`, so the agent can unzip or modify them without touching the cache."""
    import shutil
    from huggingface_hub import snapshot_download

    cache = ROOT / "data" / "gaia_cache"
    snapshot_download(repo_id="gaia-benchmark/GAIA", repo_type="dataset",
                      allow_patterns="2023/validation/*", local_dir=cache)
    copied = 0
    for p in problems:
        if p.get("file_name"):
            shutil.copy2(cache / "2023" / "validation" / p["file_name"], workspace / p["file_name"])
            copied += 1
    return copied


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
        with_file = [r for r in rows if has_file.get(r["task_id"])]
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
            "accuracy_with_file_problems": (
                sum(r["correct"] for r in with_file) / len(with_file) if with_file else None
            ),
            # Ch10: GAIA's official scorer (more lenient on formatting) and how often each tool ran
            "accuracy_official": (
                sum(bool(r.get("correct_official")) for r in rows) / len(rows)
                if rows and all("correct_official" in r for r in rows) else None
            ),
            "tool_calls_per_problem": {
                name: total / len(rows)
                for name, total in sorted(
                    sum((Counter(r.get("tools_used") or {}) for r in rows), Counter()).items(),
                    key=lambda kv: -kv[1],
                )
            } if rows else {},
        }
    return summary


def print_summary(summary: dict[str, dict], cost_usd: float, seconds: float) -> None:
    for model, s in summary.items():
        spread = f" (runs: {s['scores']})" if len(s["scores"]) > 1 else ""
        steps = f"{s['mean_steps']:.1f}" if s["mean_steps"] is not None else "-"
        pct = lambda x: f"{x:.0%}" if x is not None else "-"
        print(f"\n{model}")
        print(f"  correct        {s['mean_correct']:.1f}/{s['n_problems']} = {s['accuracy']:.0%}{spread}")
        print(f"  no-file subset {pct(s['accuracy_without_file_problems'])}   "
              f"file subset {pct(s.get('accuracy_with_file_problems'))}")
        print(f"  judged solvable {s['judged_solvable']:.1f}   errors {s['errors']:.1f}   mean steps {steps}")
        if s.get("accuracy_official") is not None:
            print(f"  official GAIA scorer {s['accuracy_official']:.0%}")
        if s.get("tool_calls_per_problem"):
            print("  tool calls/problem " + ", ".join(f"{n} {v:.1f}" for n, v in s["tool_calls_per_problem"].items()))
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
    agent_kwargs = {}
    if args.compress:
        from agent.callbacks import search_compressor
        agent_kwargs["after_tool_callbacks"] = [search_compressor]
    tools = await build_tools(args.tools, files=args.files, plan=args.plan, reflect=args.reflect, code=args.code,
                              researcher_model=args.researcher_model if args.researcher else None,
                              researcher_callbacks=agent_kwargs.get("after_tool_callbacks"))
    if args.optimize_context:
        from agent.llm import LlmClient
        from agent.memory import ContextOptimizer
        agent_kwargs["before_llm_callbacks"] = [
            ContextOptimizer(LlmClient(model=args.summary_model), token_threshold=args.optimize_context)
        ]
    if args.code:
        agent_kwargs["code_execution"] = "e2b"
    if args.files:
        import agent.tools.file_tools as file_tools
        file_tools.MEDIA_MODEL = args.media_model

    n_files = sum(bool(p.get("file_name")) for p in problems)
    print(f"GAIA level {args.level}: {len(problems)} problems ({n_files} with files) x {len(models)} model(s) "
          f"x {args.repeats} repeat(s), tools={args.tools}"
          + (f" [{', '.join(getattr(t, 'name', None) or t.__name__ for t in tools)}]" if tools else ""))

    cost = CostTracker.install()
    t0 = time.perf_counter()
    runs = []
    with tempfile.TemporaryDirectory(prefix="gaia_workspace_") as tmp:
        files_dir = None
        if args.files:
            files_dir = Path(tmp)
            print(f"copied {prepare_workspace(problems, files_dir)} attachment(s) to a temp workspace")
        for i in range(args.repeats):
            if args.repeats > 1:
                print(f"\nrepeat {i + 1}/{args.repeats}")
            if files_dir and i > 0:  # fresh copies, so one repeat's unzip/edits can't help the next
                shutil.rmtree(files_dir)
                files_dir.mkdir()
                prepare_workspace(problems, files_dir)
            runs.append(await run_experiment(problems, models, tools=tools, max_steps=args.max_steps,
                                             files_dir=files_dir, agent_kwargs=agent_kwargs))
    seconds = time.perf_counter() - t0

    summary = summarize(runs, problems)
    print_summary(summary, cost.usd, seconds)
    if args.compress or args.files or args.code:
        print("note: cost covers LiteLLM calls only, not embeddings (--compress), media analysis (--files) "
              "or E2B sandbox time (--code)")

    if not args.no_save:
        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        extras = [x for x, on in (("files", args.files), ("compress", args.compress),
                                  (f"ctx{args.optimize_context}", args.optimize_context),
                                  ("plan", args.plan), ("reflect", args.reflect), ("code", args.code),
                                  ("researcher", args.researcher)) if on]
        slug = "-".join(filter(None, [args.tools, *extras, *(m.split("/")[-1] for m in models),
                                      args.label.replace(" ", "_")]))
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

    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
